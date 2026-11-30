"""
Step 5: Validate computer vision detection and cropping.

Tests:
- All 144 incident images
- Manifest bounding boxes
- Detection source
- Bounding-box boundaries
- Non-empty crops
- Six visual previews
"""

import json
import os

from collections import Counter

from PIL import Image, ImageDraw

from config import DATA_DIR
from detector import detect, crop_to_defect


DEFECTS = [
    "cap_missing",
    "cap_tilted",
    "seal_failure",
    "label_misaligned",
    "contamination",
    "glass_damage",
]

EXPECTED_TOTAL = 144
EXPECTED_PER_TYPE = 24


def make_preview(image, detection, crop, output_path):
    """Save an original image with bbox beside its generated crop."""

    original = image.convert("RGB").copy()

    draw = ImageDraw.Draw(original)

    x0, y0, x1, y1 = detection.bbox

    draw.rectangle(
        (x0, y0, x1, y1),
        outline=(255, 0, 0),
        width=3,
    )

    canvas_height = max(
        original.height,
        crop.height
    ) + 28

    canvas = Image.new(
        "RGB",
        (original.width + crop.width, canvas_height),
        (245, 245, 245),
    )

    canvas.paste(original, (0, 28))
    canvas.paste(crop.convert("RGB"), (original.width, 28))

    draw = ImageDraw.Draw(canvas)

    draw.text(
        (5, 7),
        f"Original + bbox: {detection.source}",
        fill=(0, 0, 0),
    )

    draw.text(
        (original.width + 5, 7),
        "Cropped region",
        fill=(0, 0, 0),
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    canvas.save(output_path)


def main():

    print("=" * 65)
    print("VISUAL DEFECT INTELLIGENCE")
    print("COMPUTER VISION DETECTOR VALIDATION")
    print("=" * 65)

    manifest_path = DATA_DIR / "manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    with manifest_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Manifest must contain a list.")

    configured_weights = os.getenv("YOLO_WEIGHTS", "").strip()

    if configured_weights:
        print("Detection mode: Configured YOLO model")
    else:
        print("Detection mode: Manifest bounding-box fallback")

    print("Total manifest records:", len(records))

    errors = []
    category_counts = Counter()
    source_counts = Counter()

    processed = 0
    previews_created = set()

    preview_dir = DATA_DIR / "detector_previews"

    for record in records:

        defect = record.get("defect_type")

        image_relative = record.get("image_path")

        if not defect or not image_relative:
            errors.append("Incident has missing defect or image path.")
            continue

        if defect not in DEFECTS:
            errors.append(
                f"Unknown defect category: {defect}"
            )
            continue

        category_counts[defect] += 1

        image_path = DATA_DIR / image_relative

        if not image_path.exists():
            errors.append(
                f"Missing image: {image_path}"
            )
            continue

        try:
            with Image.open(image_path) as source_image:
                image = source_image.convert("RGB")

            detections = detect(
                image,
                fallback_bbox=record.get("bbox"),
            )

            if not detections:
                errors.append(
                    f"No detection returned: {record.get('incident_id')}"
                )
                continue

            # Use the highest-scoring detection.
            best = max(
                detections,
                key=lambda item: item.score
            )

            crop = crop_to_defect(
                image,
                best,
                margin=0.08,
            )

            if crop.width <= 0 or crop.height <= 0:
                raise ValueError("Empty crop produced.")

            if crop.width > image.width or crop.height > image.height:
                raise ValueError("Crop unexpectedly exceeds image dimensions.")

            source_counts[best.source] += 1
            processed += 1

            # One preview per defect category.
            if defect not in previews_created:

                preview_path = (
                    preview_dir / f"{defect}_preview.png"
                )

                make_preview(
                    image,
                    best,
                    crop,
                    preview_path,
                )

                previews_created.add(defect)

            if processed % 24 == 0:
                print(
                    f"Processed {processed}/{len(records)} images"
                )

        except Exception as exc:
            errors.append(
                f"{record.get('incident_id', 'UNKNOWN')}: {exc}"
            )

    print("\n========== CATEGORY VALIDATION ==========")

    for defect in DEFECTS:

        count = category_counts[defect]

        print(f"{defect:22s}: {count}")

        if count != EXPECTED_PER_TYPE:
            errors.append(
                f"{defect}: Expected 24 records, found {count}"
            )

    print("\n========== DETECTION SOURCE ==========")

    for source, count in sorted(source_counts.items()):
        print(f"{source:22s}: {count}")

    print("\n========== CROPPING VALIDATION ==========")

    print("Processed incidents:", processed)
    print("Expected incidents:", EXPECTED_TOTAL)
    print("Visual previews:", len(previews_created))
    print("Preview directory:", preview_dir)

    if processed != EXPECTED_TOTAL:
        errors.append(
            f"Expected {EXPECTED_TOTAL} processed records, "
            f"found {processed}"
        )

    if previews_created != set(DEFECTS):
        errors.append(
            "One or more defect-category previews are missing."
        )

    summary = {
        "total_records": len(records),
        "processed_records": processed,
        "category_counts": dict(category_counts),
        "detection_sources": dict(source_counts),
        "visual_previews": sorted(previews_created),
        "errors": errors,
    }

    summary_path = DATA_DIR / "detector_validation.json"

    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n========== FINAL RESULT ==========")

    if errors:
        print("VALIDATION FAILED")

        for error in errors:
            print("-", error)

        print("Summary saved:", summary_path)

        raise SystemExit(1)

    print("Detection pipeline: PASSED")
    print("Bounding-box validation: PASSED")
    print("Cropping validation: PASSED")
    print("144 incident images processed.")
    print("6 defect-category previews generated.")
    print("SUCCESS: Detector pipeline validated.")

    print("\nSummary saved:", summary_path)


if __name__ == "__main__":
    main()
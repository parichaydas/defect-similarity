"""Validate the synthetic manufacturing defect dataset."""

import json
from collections import Counter

from PIL import Image

from config import DATA_DIR


DEFECTS = [
    "cap_missing",
    "cap_tilted",
    "seal_failure",
    "label_misaligned",
    "contamination",
    "glass_damage",
]

EXPECTED_PER_TYPE = 24
EXPECTED_INCIDENTS = 144
EXPECTED_QUERIES = 6
EXPECTED_SIZE = (256, 384)

REQUIRED_FIELDS = [
    "incident_id",
    "image_path",
    "bbox",
    "defect_type",
    "severity",
    "status",
    "line_id",
    "product",
    "timestamp",
    "description",
    "root_cause",
    "resolution",
]


def main():
    errors = []
    counts = Counter()
    incident_ids = set()

    manifest_path = DATA_DIR / "manifest.json"

    if not manifest_path.exists():
        raise SystemExit(
            f"ERROR: Manifest not found: {manifest_path}"
        )

    with manifest_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise SystemExit("ERROR: Manifest must contain a JSON list.")

    print("=" * 55)
    print("VISUAL DEFECT DATASET VALIDATION")
    print("=" * 55)

    if len(records) != EXPECTED_INCIDENTS:
        errors.append(
            f"Expected 144 incidents, found {len(records)}"
        )

    for index, record in enumerate(records, start=1):

        missing = [
            field for field in REQUIRED_FIELDS
            if field not in record
        ]

        if missing:
            errors.append(
                f"Record {index}: Missing fields {missing}"
            )
            continue

        incident_id = record["incident_id"]

        if incident_id in incident_ids:
            errors.append(
                f"Duplicate incident ID: {incident_id}"
            )

        incident_ids.add(incident_id)

        defect = record["defect_type"]
        counts[defect] += 1

        if defect not in DEFECTS:
            errors.append(
                f"Invalid defect category: {defect}"
            )

        if record["status"] not in ["open", "resolved"]:
            errors.append(
                f"{incident_id}: Invalid status"
            )

        if record["status"] == "resolved":
            if not record["root_cause"] or not record["resolution"]:
                errors.append(
                    f"{incident_id}: Missing resolution details"
                )

        image_path = DATA_DIR / record["image_path"]

        if not image_path.exists():
            errors.append(
                f"{incident_id}: Image missing: {image_path}"
            )
            continue

        try:
            with Image.open(image_path) as image:
                width, height = image.size

                if image.size != EXPECTED_SIZE:
                    errors.append(
                        f"{incident_id}: Invalid image size {image.size}"
                    )

                bbox = record["bbox"]

                if (
                    not isinstance(bbox, list)
                    or len(bbox) != 4
                    or not all(
                        isinstance(v, (int, float))
                        for v in bbox
                    )
                ):
                    errors.append(
                        f"{incident_id}: Invalid bounding box"
                    )
                else:
                    x0, y0, x1, y1 = bbox

                    if not (
                        0 <= x0 < x1 <= width
                        and 0 <= y0 < y1 <= height
                    ):
                        errors.append(
                            f"{incident_id}: Bounding box out of bounds"
                        )

        except Exception as exc:
            errors.append(
                f"{incident_id}: Image cannot be opened: {exc}"
            )

    print("\nINCIDENT COUNTS")

    for defect in DEFECTS:
        count = counts[defect]
        print(f"{defect:22s}: {count}")

        if count != EXPECTED_PER_TYPE:
            errors.append(
                f"{defect}: Expected 24 incidents, found {count}"
            )

    image_files = list((DATA_DIR / "images").glob("*.png"))

    print("\nIMAGE VALIDATION")
    print(f"Incident records: {len(records)}")
    print(f"Image files:      {len(image_files)}")

    query_dir = DATA_DIR / "queries"
    query_count = 0

    for defect in DEFECTS:
        query_path = query_dir / f"{defect}.png"

        if not query_path.exists():
            errors.append(
                f"Missing query image: {query_path}"
            )
            continue

        query_count += 1

        try:
            with Image.open(query_path) as image:
                if image.size != EXPECTED_SIZE:
                    errors.append(
                        f"{defect}: Invalid query image size"
                    )
        except Exception as exc:
            errors.append(
                f"{defect}: Query image cannot be opened: {exc}"
            )

    print(f"Query images:     {query_count}")

    if len(image_files) != EXPECTED_INCIDENTS:
        errors.append(
            f"Expected 144 incident PNG files, found {len(image_files)}"
        )

    print("\nVALIDATION RESULT")

    if errors:
        print(f"FAILED: {len(errors)} issue(s) found.")

        for error in errors:
            print("-", error)

        raise SystemExit(1)

    print("SUCCESS: All dataset checks passed.")
    print("144 incident images validated.")
    print("6 query images validated.")
    print("6 defect categories validated.")
    print("Incident metadata and bounding boxes validated.")


if __name__ == "__main__":
    main()
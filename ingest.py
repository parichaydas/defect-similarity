
"""
Visual Defect Intelligence
Detect -> Crop -> Embed -> Upsert into Qdrant.

Usage:
    python ingest.py
    python ingest.py --batch-size 16
    python ingest.py --recreate

IMPORTANT:
    Do not use --recreate unless you intentionally want
    to delete and recreate the existing Qdrant collection.
"""

import argparse
import json
import uuid
from collections import Counter

from PIL import Image
from qdrant_client import models

import qdrant_store as qs

from config import COLLECTION, DATA_DIR
from detector import crop_to_defect, detect
from embeddings import embed_images, embed_texts


def load_manifest():
    """Load and validate the synthetic incident manifest."""

    manifest_path = DATA_DIR / "manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest file not found: {manifest_path}"
        )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    if not isinstance(manifest, list) or not manifest:
        raise ValueError(
            "Manifest must contain a non-empty list of incidents."
        )

    print(f"Loaded manifest records: {len(manifest)}")

    return manifest


def process_incident(rec):
    """
    Detect the defect region and crop the image.

    Uses the existing detector:
    - YOLO if configured and available.
    - Manifest bounding-box fallback otherwise.
    """

    incident_id = rec["incident_id"]
    image_path = DATA_DIR / rec["image_path"]

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Image not found for {incident_id}: {image_path}"
        )

    with Image.open(image_path) as source:
        image = source.convert("RGB")

    detections = detect(
        image,
        fallback_bbox=rec.get("bbox")
    )

    if not detections:
        raise RuntimeError(
            f"No defect detection returned for {incident_id}"
        )

    best = max(
        detections,
        key=lambda detection: detection.score
    )

    # Store detector information in incident metadata.
    rec["detector_label"] = best.label
    rec["detector_score"] = round(best.score, 3)
    rec["detector_source"] = best.source

    # Crop the detected defect region.
    crop = crop_to_defect(image, best)

    return crop


def build_qdrant_points(chunk, image_vectors, text_vectors):
    """Create one Qdrant point for every incident."""

    if not (
        len(chunk) == len(image_vectors) == len(text_vectors)
    ):
        raise RuntimeError(
            "Embedding count mismatch: "
            f"records={len(chunk)}, "
            f"image_vectors={len(image_vectors)}, "
            f"text_vectors={len(text_vectors)}"
        )

    points = []

    for rec, image_vector, text_vector in zip(
        chunk,
        image_vectors,
        text_vectors
    ):
        incident_id = rec["incident_id"]

        # Deterministic ID prevents duplicate points
        # when ingestion is run again.
        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                incident_id
            )
        )

        # Exclude bbox because detector metadata is stored
        # separately and the bbox is not needed for search.
        payload = {
            key: value
            for key, value in rec.items()
            if key != "bbox"
        }

        point = models.PointStruct(
            id=point_id,
            vector={
                "image": image_vector,
                "description": text_vector
            },
            payload=payload
        )

        points.append(point)

    return points


def main():

    parser = argparse.ArgumentParser(
        description="Ingest synthetic defect incidents into Qdrant."
    )

    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete and recreate the existing Qdrant collection."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of incidents to process in each batch."
    )

    args = parser.parse_args()

    if args.batch_size <= 0:
        parser.error("--batch-size must be greater than zero.")

    print("=" * 65)
    print("VISUAL DEFECT INTELLIGENCE - DATA INGESTION")
    print("=" * 65)

    # 1. Load the synthetic dataset.
    manifest = load_manifest()

    total_records = len(manifest)

    # 2. Connect to Qdrant.
    client = qs.get_client()

    print(f"Qdrant collection: {COLLECTION}")

    # Existing collection is reused unless --recreate is given.
    qs.create_collection(
        client,
        recreate=args.recreate
    )

    print("Qdrant collection ready.")

    # 3. Process the complete manifest in batches.
    detector_sources = Counter()
    processed_records = 0

    for start in range(
        0,
        total_records,
        args.batch_size
    ):

        chunk = manifest[
            start:start + args.batch_size
        ]

        print("\n" + "-" * 65)
        print(
            f"Processing batch: "
            f"{start + 1} to {start + len(chunk)} "
            f"of {total_records}"
        )
        print("-" * 65)

        crops = []

        # IMPORTANT:
        # Every incident in the batch must be processed here.
        for rec in chunk:

            crop = process_incident(rec)

            crops.append(crop)

            detector_sources[
                rec["detector_source"]
            ] += 1

            print(
                f"Processed: {rec['incident_id']} | "
                f"Defect: {rec['defect_type']} | "
                f"Detector: {rec['detector_source']}"
            )

        # 4. Generate CLIP image embeddings.
        image_vectors = embed_images(crops)

        # 5. Generate CLIP text embeddings.
        descriptions = [
            rec["description"]
            for rec in chunk
        ]

        text_vectors = embed_texts(descriptions)

        # 6. Build one Qdrant point per incident.
        points = build_qdrant_points(
            chunk,
            image_vectors,
            text_vectors
        )

        if len(points) != len(chunk):
            raise RuntimeError(
                "Point count does not match batch record count."
            )

        # 7. Upsert the complete batch into Qdrant.
        client.upsert(
            collection_name=COLLECTION,
            points=points,
            wait=True
        )

        processed_records += len(chunk)

        print(
            f"\nUpserted: "
            f"{processed_records}/{total_records}"
        )

    # 8. Verify final Qdrant point count.
    final_count = client.count(
        collection_name=COLLECTION,
        exact=True
    ).count

    print("\n" + "=" * 65)
    print("INGESTION SUMMARY")
    print("=" * 65)

    print(f"Manifest records:       {total_records}")
    print(f"Processed records:      {processed_records}")
    print(f"Qdrant indexed points:  {final_count}")

    print("\nDetector source distribution:")

    for source, count in sorted(detector_sources.items()):
        print(f"{source:<22}: {count}")

    # 9. Final validation.
    if processed_records != total_records:
        raise RuntimeError(
            f"Expected {total_records} processed records, "
            f"but processed {processed_records}."
        )

    if final_count != total_records:
        raise RuntimeError(
            f"Expected {total_records} Qdrant points, "
            f"but found {final_count}."
        )

    print("\n" + "=" * 65)
    print("SUCCESS: ALL INCIDENTS INDEXED IN QDRANT")
    print("=" * 65)


if __name__ == "__main__":
    main()

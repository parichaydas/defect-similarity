
"""
STEP 8 - BATCH DEFECT INSPECTION

Features:
1. Load multiple incoming defect images.
2. Generate CLIP image embeddings.
3. Search historical incidents using Qdrant batch search.
4. Retrieve top-k similar incidents.
5. Include root cause and resolution information.
6. Generate JSON and CSV inspection reports.

Default input:
    data/queries/

Default output:
    reports/batch_inspection/
"""

import argparse
import csv
import json

from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

import qdrant_store as qs

from config import COLLECTION, DATA_DIR
from embeddings import embed_images


SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg"
}


def discover_images(input_dir: Path):
    """Find supported image files in the input directory."""

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Input directory does not exist: {input_dir}"
        )

    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)

    images = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not images:
        raise RuntimeError(
            f"No supported images found in {input_dir}"
        )

    return images


def load_image(path: Path):
    """Load an image safely as RGB."""

    with Image.open(path) as source:
        return source.convert("RGB")


def create_match_record(hit, rank: int):
    """Convert a Qdrant result into a report-friendly dictionary."""

    payload = hit.payload or {}

    return {
        "rank": rank,
        "similarity_score": round(float(hit.score), 5),
        "incident_id": payload.get("incident_id"),
        "defect_type": payload.get("defect_type"),
        "severity": payload.get("severity"),
        "status": payload.get("status"),
        "line_id": payload.get("line_id"),
        "root_cause": payload.get("root_cause"),
        "resolution": payload.get("resolution"),
        "historical_image_path": payload.get("image_path")
    }


def save_json_report(report, output_dir: Path):
    """Save complete batch inspection results as JSON."""

    output_path = output_dir / "batch_inspection.json"

    output_path.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    return output_path


def save_csv_report(results, skipped, output_dir: Path):
    """Save one row per query-image / historical-match pair."""

    output_path = output_dir / "batch_inspection.csv"

    fieldnames = [
        "query_image",
        "rank",
        "similarity_score",
        "incident_id",
        "defect_type",
        "severity",
        "status",
        "line_id",
        "root_cause",
        "resolution",
        "historical_image_path"
    ]

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for item in results:
            for match in item["matches"]:

                row = {
                    "query_image": item["query_image"],
                    **match
                }

                writer.writerow(row)

        # Record files that could not be inspected.
        for item in skipped:
            writer.writerow({
                "query_image": item["image"],
                "root_cause": (
                    "SKIPPED: " + item["error"]
                )
            })

    return output_path


def main():

    parser = argparse.ArgumentParser(
        description="Batch synthetic defect inspection using Qdrant."
    )

    parser.add_argument(
        "--input-dir",
        default=str(DATA_DIR / "queries"),
        help="Directory containing incoming defect images."
    )

    parser.add_argument(
        "--output-dir",
        default="reports/batch_inspection",
        help="Directory for JSON and CSV reports."
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of historical matches per image."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of images processed in each batch."
    )

    parser.add_argument(
        "--status",
        choices=["any", "resolved", "open"],
        default="resolved",
        help="Historical incident status filter."
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 68)
    print("STEP 8 - BATCH DEFECT INSPECTION")
    print("=" * 68)

    # 1. Connect to Qdrant.
    client = qs.get_client()

    if not client.collection_exists(COLLECTION):
        raise RuntimeError(
            f"Qdrant collection not found: {COLLECTION}"
        )

    indexed_count = client.count(
        COLLECTION,
        exact=True
    ).count

    if indexed_count == 0:
        raise RuntimeError(
            "Qdrant collection is empty. Run ingestion first."
        )

    print(f"Collection: {COLLECTION}")
    print(f"Indexed incidents: {indexed_count}")

    # 2. Discover incoming images.
    image_paths = discover_images(input_dir)

    print(f"Input directory: {input_dir}")
    print(f"Images discovered: {len(image_paths)}")

    # 3. Build shared historical incident filter.
    status_filter = (
        None if args.status == "any"
        else args.status
    )

    flt = qs.build_filter(
        status=status_filter
    )

    print(f"Historical status filter: {args.status}")
    print(f"Top matches per image: {args.top_k}")

    results = []
    skipped = []

    # 4. Process incoming images in batches.
    for start in range(
        0,
        len(image_paths),
        args.batch_size
    ):

        chunk = image_paths[
            start:start + args.batch_size
        ]

        print("\n" + "-" * 68)
        print(
            f"Processing images "
            f"{start + 1} to {start + len(chunk)} "
            f"of {len(image_paths)}"
        )
        print("-" * 68)

        valid_paths = []
        images = []

        # Load each image and handle invalid files.
        for path in chunk:

            try:
                image = load_image(path)

                valid_paths.append(path)
                images.append(image)

            except Exception as exc:

                skipped.append({
                    "image": path.name,
                    "error": str(exc)
                })

                print(
                    f"SKIPPED: {path.name} | {exc}"
                )

        if not images:
            continue

        # 5. Generate image embeddings.
        image_vectors = embed_images(images)

        if len(image_vectors) != len(valid_paths):
            raise RuntimeError(
                "Image embedding count mismatch."
            )

        # 6. Perform Qdrant batch similarity search.
        batch_results = qs.batch_search(
            client,
            image_vectors,
            flt=flt,
            limit=args.top_k
        )

        if len(batch_results) != len(valid_paths):
            raise RuntimeError(
                "Qdrant batch result count mismatch."
            )

        # 7. Build structured inspection results.
        for path, hits in zip(valid_paths, batch_results):

            matches = [
                create_match_record(hit, rank)
                for rank, hit in enumerate(hits, start=1)
            ]

            inspection = {
                "query_image": path.name,
                "matches_found": len(matches),
                "matches": matches
            }

            results.append(inspection)

            if matches:

                best = matches[0]

                print(
                    f"{path.name:<24} -> "
                    f"{best['incident_id']} | "
                    f"{best['defect_type']} | "
                    f"score={best['similarity_score']}"
                )

            else:

                print(
                    f"{path.name:<24} -> "
                    "No historical matches found"
                )

    # 8. Create the final report.
    total_matches = sum(
        item["matches_found"]
        for item in results
    )

    report = {
        "project": "Visual Quality Inspection and Defect Intelligence",
        "step": 8,
        "report_type": "Batch Defect Inspection",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "collection": COLLECTION,
        "indexed_incidents": indexed_count,
        "input_directory": str(input_dir),
        "filters": {
            "status": args.status,
            "top_k": args.top_k
        },
        "summary": {
            "images_discovered": len(image_paths),
            "images_processed": len(results),
            "images_skipped": len(skipped),
            "total_historical_matches": total_matches
        },
        "results": results,
        "skipped_images": skipped
    }

    # 9. Export JSON and CSV.
    json_path = save_json_report(
        report,
        output_dir
    )

    csv_path = save_csv_report(
        results,
        skipped,
        output_dir
    )

    # 10. Final summary.
    print("\n" + "=" * 68)
    print("BATCH INSPECTION SUMMARY")
    print("=" * 68)

    print(f"Images discovered:          {len(image_paths)}")
    print(f"Images processed:           {len(results)}")
    print(f"Images skipped:             {len(skipped)}")
    print(f"Historical matches:         {total_matches}")

    print("\nGenerated reports:")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")

    print("\n" + "=" * 68)

    if results and not skipped:
        print("SUCCESS: BATCH INSPECTION COMPLETED")
    elif results:
        print("COMPLETED WITH SOME SKIPPED IMAGES")
    else:
        raise RuntimeError(
            "No images could be processed successfully."
        )

    print("=" * 68)


if __name__ == "__main__":
    main()

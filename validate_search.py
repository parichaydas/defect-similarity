
"""Step 7: Validate advanced Qdrant similarity search.

Tests:
1. Image-to-image search
2. Text-to-image search
3. Hybrid image + text search with RRF
4. Defect-category filtering
5. Resolved-status filtering
6. Production-line filtering
7. Batch image search with a shared filter

This script does not recreate or modify the collection.
"""

import json
from collections import Counter
from pathlib import Path

from PIL import Image

import qdrant_store as qs
from config import COLLECTION, DATA_DIR
from embeddings import embed_images, embed_texts


def load_query_image(name: str) -> Image.Image:
    path = DATA_DIR / "queries" / f"{name}.png"

    if not path.exists():
        raise FileNotFoundError(f"Query image not found: {path}")

    return Image.open(path).convert("RGB")


def validate_hits(
    title: str,
    hits: list,
    expected_types: set | None = None,
    expected_status: str | None = None,
    expected_line: str | None = None,
) -> None:
    print(f"\n{'=' * 65}")
    print(title)
    print("=" * 65)

    if not hits:
        raise AssertionError(f"FAILED: No search results for {title}")

    for hit in hits:
        payload = hit.payload or {}
        defect_type = payload.get("defect_type")
        status = payload.get("status")
        line_id = payload.get("line_id")

        if expected_types and defect_type not in expected_types:
            raise AssertionError(
                f"Unexpected defect category: {defect_type}"
            )

        if expected_status and status != expected_status:
            raise AssertionError(
                f"Unexpected status: {status}"
            )

        if expected_line and line_id != expected_line:
            raise AssertionError(
                f"Unexpected production line: {line_id}"
            )

        print(
            f"Score: {hit.score:.4f} | "
            f"Incident: {payload.get('incident_id')} | "
            f"Defect: {defect_type} | "
            f"Status: {status} | "
            f"Line: {line_id}"
        )

    print(f"PASSED: {title} ({len(hits)} results)")


def main():
    print("=" * 65)
    print("STEP 7 - ADVANCED SIMILARITY SEARCH VALIDATION")
    print("=" * 65)

    # 1. Connect to Qdrant and validate the existing collection.
    client = qs.get_client()

    if not client.collection_exists(COLLECTION):
        raise RuntimeError(
            f"Collection '{COLLECTION}' does not exist. "
            "Check your previous ingestion step."
        )

    actual_count = client.count(
        COLLECTION, exact=True
    ).count

    manifest_path = DATA_DIR / "manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_count = len(manifest)

    print(f"Collection: {COLLECTION}")
    print(f"Manifest records: {expected_count}")
    print(f"Qdrant points: {actual_count}")

    if actual_count != expected_count:
        raise AssertionError(
            "Collection point count does not match manifest count."
        )

    print("PASSED: Collection and point-count validation")

    # 2. Image-to-image search with defect-category filtering.
    cap_image = load_query_image("cap_tilted")
    cap_vector = embed_images([cap_image])[0]

    cap_filter = qs.build_filter(
        defect_types=["cap_missing", "cap_tilted"]
    )

    image_hits = qs.search(
        client,
        image_vec=cap_vector,
        flt=cap_filter,
        limit=5,
    )

    validate_hits(
        "TEST 1 - IMAGE-TO-IMAGE SEARCH",
        image_hits,
        expected_types={"cap_missing", "cap_tilted"},
    )

    # 3. Text-to-image search.
    text_vector = embed_texts([
        "Seal failure with liquid leaking from the bottle cap"
    ])[0]

    text_hits = qs.search(
        client,
        text_vec=text_vector,
        limit=5,
    )

    validate_hits(
        "TEST 2 - TEXT-TO-IMAGE SEARCH",
        text_hits,
    )

    # 4. Hybrid image + text search using RRF.
    seal_image = load_query_image("seal_failure")
    seal_image_vector = embed_images([seal_image])[0]

    seal_text_vector = embed_texts([
        "Bottle cap seal failure with visible liquid leakage"
    ])[0]

    seal_filter = qs.build_filter(
        defect_types=["seal_failure"]
    )

    hybrid_hits = qs.search(
        client,
        image_vec=seal_image_vector,
        text_vec=seal_text_vector,
        flt=seal_filter,
        limit=5,
    )

    validate_hits(
        "TEST 3 - HYBRID SEARCH WITH RRF",
        hybrid_hits,
        expected_types={"seal_failure"},
    )

    # 5. Status filtering: resolved incidents only.
    glass_image = load_query_image("glass_damage")
    glass_vector = embed_images([glass_image])[0]

    resolved_filter = qs.build_filter(
        status="resolved"
    )

    resolved_hits = qs.search(
        client,
        image_vec=glass_vector,
        flt=resolved_filter,
        limit=5,
    )

    validate_hits(
        "TEST 4 - RESOLVED INCIDENT FILTER",
        resolved_hits,
        expected_status="resolved",
    )

    # 6. Production-line filtering.
    line_id = manifest[0]["line_id"]

    line_filter = qs.build_filter(
        line_ids=[line_id]
    )

    line_hits = qs.search(
        client,
        image_vec=cap_vector,
        flt=line_filter,
        limit=5,
    )

    validate_hits(
        f"TEST 5 - PRODUCTION LINE FILTER ({line_id})",
        line_hits,
        expected_line=line_id,
    )

    # 7. Batch search: multiple query images, one shared filter.
    batch_names = [
        "cap_missing",
        "seal_failure",
        "contamination",
        "glass_damage",
    ]

    batch_images = [
        load_query_image(name) for name in batch_names
    ]

    batch_vectors = embed_images(batch_images)

    batch_filter = qs.build_filter(
        status="resolved"
    )

    batch_results = qs.batch_search(
        client,
        batch_vectors,
        flt=batch_filter,
        limit=3,
    )

    if len(batch_results) != len(batch_names):
        raise AssertionError(
            "Batch result count does not match query count."
        )

    print("\n" + "=" * 65)
    print("TEST 6 - BATCH SEARCH WITH SHARED FILTER")
    print("=" * 65)

    for name, hits in zip(batch_names, batch_results):
        if not hits:
            raise AssertionError(
                f"No resolved match found for batch query: {name}"
            )

        best = hits[0]
        payload = best.payload or {}

        if payload.get("status") != "resolved":
            raise AssertionError(
                "Batch search returned a non-resolved incident."
            )

        print(
            f"{name:<18} -> "
            f"{payload.get('incident_id')} | "
            f"{payload.get('defect_type')} | "
            f"score={best.score:.4f} | "
            f"status={payload.get('status')}"
        )

    print("PASSED: Batch search")

    # 8. Verify category distribution in Qdrant.
    facets = qs.facet_counts(client, "defect_type")

    print("\n" + "=" * 65)
    print("QDRANT DEFECT CATEGORY FACETS")
    print("=" * 65)

    for category, count in sorted(facets.items()):
        print(f"{category:<20} {count}")

    print(f"\nTotal indexed points: {actual_count}")
    print(f"Category count: {len(facets)}")

    print("\n" + "=" * 65)
    print("STEP 7 VALIDATION COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()

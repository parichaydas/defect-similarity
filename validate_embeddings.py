"""
Step 4: Validate CLIP image and text embeddings.

Checks:
1. Six query images can be encoded.
2. Six corresponding defect descriptions can be encoded.
3. Both outputs have the expected vector dimension.
4. All vector values are finite.
5. All vectors are L2-normalized.
6. Cross-modal cosine similarities can be calculated.
"""

import json
import sys

import numpy as np
from PIL import Image

from config import DATA_DIR, DIM, MODEL_NAME
from embeddings import embed_images, embed_texts


DEFECTS = [
    "cap_missing",
    "cap_tilted",
    "seal_failure",
    "label_misaligned",
    "contamination",
    "glass_damage",
]

EXPECTED_COUNT = len(DEFECTS)
EXPECTED_NORM = 1.0
NORM_TOLERANCE = 1e-3


def load_query_images():
    """Load all six generated query images as RGB PIL images."""

    images = []

    for defect in DEFECTS:

        image_path = DATA_DIR / "queries" / f"{defect}.png"

        if not image_path.exists():
            raise FileNotFoundError(
                f"Query image not found: {image_path}"
            )

        with Image.open(image_path) as image:
            images.append(image.convert("RGB"))

    return images


def load_matching_descriptions():
    """Get one historical description for each defect category."""

    manifest_path = DATA_DIR / "manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    with manifest_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    descriptions = []

    for defect in DEFECTS:

        matching_records = [
            record
            for record in records
            if record.get("defect_type") == defect
            and isinstance(record.get("description"), str)
            and record["description"].strip()
        ]

        if not matching_records:
            raise ValueError(
                f"No description found for defect: {defect}"
            )

        descriptions.append(
            matching_records[0]["description"]
        )

    return descriptions


def validate_vectors(name, vectors, expected_count):
    """Validate shape, finite values and L2 normalization."""

    vectors = np.asarray(vectors, dtype=np.float32)

    expected_shape = (expected_count, DIM)

    print(f"\n{name}")
    print("-" * 55)
    print("Actual shape:", vectors.shape)
    print("Expected shape:", expected_shape)

    if vectors.shape != expected_shape:
        raise ValueError(
            f"{name}: Shape mismatch. "
            f"Expected {expected_shape}, found {vectors.shape}"
        )

    if not np.isfinite(vectors).all():
        raise ValueError(
            f"{name}: NaN or infinite values found."
        )

    norms = np.linalg.norm(vectors, axis=1)

    print("Minimum L2 norm:", float(norms.min()))
    print("Maximum L2 norm:", float(norms.max()))

    if not np.allclose(
        norms,
        EXPECTED_NORM,
        atol=NORM_TOLERANCE
    ):
        raise ValueError(
            f"{name}: L2 normalization validation failed."
        )

    print("Dimension validation: PASSED")
    print("Finite value validation: PASSED")
    print("L2 normalization: PASSED")

    return vectors


def main():

    print("=" * 65)
    print("VISUAL DEFECT INTELLIGENCE")
    print("CLIP IMAGE AND TEXT EMBEDDING VALIDATION")
    print("=" * 65)

    print("\nModel:", MODEL_NAME)
    print("Expected dimension:", DIM)
    print("Defect categories:", EXPECTED_COUNT)

    # 1. Load the query images
    print("\nLoading query images...")

    images = load_query_images()

    print("Loaded images:", len(images))

    # 2. Load corresponding defect descriptions
    print("\nLoading text descriptions...")

    descriptions = load_matching_descriptions()

    print("Loaded descriptions:", len(descriptions))

    # 3. Generate image embeddings
    print("\nGenerating image embeddings...")

    image_vectors = embed_images(images)

    # 4. Generate text embeddings
    print("\nGenerating text embeddings...")

    text_vectors = embed_texts(descriptions)

    # 5. Validate vector outputs
    image_vectors = validate_vectors(
        "IMAGE EMBEDDING VALIDATION",
        image_vectors,
        EXPECTED_COUNT,
    )

    text_vectors = validate_vectors(
        "TEXT EMBEDDING VALIDATION",
        text_vectors,
        EXPECTED_COUNT,
    )

    # 6. Cross-modal cosine similarity
    print("\nCROSS-MODAL SIMILARITY VALIDATION")
    print("-" * 55)

    # Both sets are L2-normalized.
    similarity_matrix = image_vectors @ text_vectors.T

    if similarity_matrix.shape != (
        EXPECTED_COUNT,
        EXPECTED_COUNT
    ):
        raise ValueError("Invalid similarity matrix shape.")

    if not np.isfinite(similarity_matrix).all():
        raise ValueError(
            "Invalid numerical values in similarity matrix."
        )

    if np.any(similarity_matrix < -1.0001) or np.any(
        similarity_matrix > 1.0001
    ):
        raise ValueError(
            "Cosine similarity values are outside the expected range."
        )

    print("Similarity matrix shape:", similarity_matrix.shape)

    print("\nCategory-wise diagnostic scores:")

    for index, defect in enumerate(DEFECTS):

        score = float(similarity_matrix[index, index])

        print(f"{defect:22s}: {score:.4f}")

    print("\nFINAL VALIDATION RESULT")
    print("=" * 65)

    print("Image embeddings: PASSED")
    print("Text embeddings: PASSED")
    print("Vector dimensions: PASSED")
    print("Finite values: PASSED")
    print("L2 normalization: PASSED")
    print("Cross-modal comparison: PASSED")

    print("\nSUCCESS: CLIP embedding pipeline validated.")


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print("\nVALIDATION FAILED:", exc)
        sys.exit(1)
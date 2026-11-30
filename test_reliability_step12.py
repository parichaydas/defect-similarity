
"""
STEP 12 - TESTING AND RELIABILITY

Project:
    Visual Quality Inspection and Defect Intelligence

Tests:
    1. Synthetic manifest validation
    2. Historical image integrity
    3. Query image integrity
    4. Corrupted image handling
    5. Empty and missing input folders
    6. Unsupported file handling
    7. Invalid CLI parameter handling
    8. Detector and cropping validation
    9. CLIP embedding validation
    10. Qdrant connection and collection validation
    11. Qdrant payload integrity
    12. Qdrant category/status/line facets
    13. Missing collection detection
    14. Empty search handling
    15. Image, text and hybrid search
    16. Category metadata filtering
    17. Status and line filtering
    18. Batch search consistency
    19. Batch search filtering
    20. Step 8, 10 and 11 report validation

Usage:
    python -m unittest -v test_reliability_step12.py

This test suite does not delete, recreate, or insert
points into the existing Qdrant collection.
"""

import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest

from collections import Counter
from pathlib import Path

import numpy as np

from PIL import Image, UnidentifiedImageError

import qdrant_store as qs

from config import COLLECTION, DATA_DIR
from detector import detect, crop_to_defect
from embeddings import embed_images, embed_texts

from batch_inspect import (
    discover_images,
    load_image
)

from camera_simulator import (
    discover_camera_frames,
    capture_frame
)


# ---------------------------------------------------------
# 1. PROJECT CONFIGURATION
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

MANIFEST_PATH = Path(DATA_DIR) / "manifest.json"

QUERY_DIR = Path(DATA_DIR) / "queries"

REPORT_DIR = BASE_DIR / "reports"

EXPECTED_TOTAL_RECORDS = 144

EXPECTED_CATEGORY_COUNT = 24

EXPECTED_CATEGORIES = {
    "cap_missing",
    "cap_tilted",
    "seal_failure",
    "label_misaligned",
    "contamination",
    "glass_damage"
}

EXPECTED_EMBEDDING_DIM = 512

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg"
}


# ---------------------------------------------------------
# 2. REUSABLE TEST HELPERS
# ---------------------------------------------------------

def load_manifest_file():
    """Load the synthetic dataset manifest."""

    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    with MANIFEST_PATH.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def load_query_images():
    """Load all six synthetic query images."""

    if not QUERY_DIR.is_dir():
        raise FileNotFoundError(
            f"Query directory not found: {QUERY_DIR}"
        )

    images = []

    for path in sorted(QUERY_DIR.iterdir()):

        if (
            path.is_file()
            and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ):

            with Image.open(path) as source:
                image = source.convert("RGB")

            images.append({
                "name": path.name,
                "category": path.stem.lower(),
                "image": image
            })

    return images


def validate_vector(vector):
    """Validate vector dimension, finite values and L2 norm."""

    array = np.asarray(vector, dtype=np.float32)

    if array.ndim != 1:
        raise AssertionError(
            f"Expected one-dimensional vector, got {array.shape}"
        )

    if array.shape[0] != EXPECTED_EMBEDDING_DIM:
        raise AssertionError(
            f"Expected {EXPECTED_EMBEDDING_DIM} dimensions, "
            f"got {array.shape[0]}"
        )

    if not np.all(np.isfinite(array)):
        raise AssertionError(
            "Embedding contains NaN or infinite values."
        )

    norm = float(np.linalg.norm(array))

    if not math.isclose(
        norm,
        1.0,
        rel_tol=0.0,
        abs_tol=0.02
    ):
        raise AssertionError(
            f"Expected normalized vector with norm near 1. "
            f"Actual norm: {norm}"
        )

    return True


# ---------------------------------------------------------
# 3. RELIABILITY TEST SUITE
# ---------------------------------------------------------

class TestStep12Reliability(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.manifest = load_manifest_file()

        cls.category_counts = Counter(
            rec["defect_type"]
            for rec in cls.manifest
        )

        cls.client = None
        cls.client_error = None
        cls.collection_exists = False

        cls.vector_cache = {}

        try:

            cls.client = qs.get_client()

            cls.collection_exists = (
                cls.client.collection_exists(COLLECTION)
            )

        except Exception as exc:

            cls.client_error = str(exc)

    # -----------------------------------------------------
    # COMMON HELPERS
    # -----------------------------------------------------

    def require_qdrant_connection(self):

        if self.client_error:
            self.skipTest(
                f"Qdrant connection unavailable: "
                f"{self.client_error}"
            )

    def require_collection(self):

        self.require_qdrant_connection()

        if not self.collection_exists:
            self.skipTest(
                f"Qdrant collection not available: {COLLECTION}"
            )

    def vector_for(self, category):

        if category in self.vector_cache:
            return self.vector_cache[category]

        path = QUERY_DIR / f"{category}.png"

        if not path.is_file():
            raise FileNotFoundError(path)

        with Image.open(path) as source:
            image = source.convert("RGB")

        vector = embed_images([image])[0]

        self.vector_cache[category] = vector

        return vector

    # =====================================================
    # TEST 01 - MANIFEST INTEGRITY
    # =====================================================

    def test_01_manifest_has_144_records(self):

        self.assertEqual(
            len(self.manifest),
            EXPECTED_TOTAL_RECORDS
        )

        self.assertIsInstance(
            self.manifest,
            list
        )

        print("\nPASS: Manifest contains 144 incidents.")

    # =====================================================
    # TEST 02 - DEFECT CATEGORY DISTRIBUTION
    # =====================================================

    def test_02_manifest_has_six_balanced_categories(self):

        self.assertEqual(
            set(self.category_counts.keys()),
            EXPECTED_CATEGORIES
        )

        for category in EXPECTED_CATEGORIES:

            self.assertEqual(
                self.category_counts[category],
                EXPECTED_CATEGORY_COUNT,
                f"Incorrect count for {category}"
            )

        print(
            "\nPASS: Six categories with 24 records each."
        )

    # =====================================================
    # TEST 03 - HISTORICAL IMAGE INTEGRITY
    # =====================================================

    def test_03_all_historical_images_are_readable(self):

        processed = 0

        for rec in self.manifest:

            path = Path(DATA_DIR) / rec["image_path"]

            self.assertTrue(
                path.is_file(),
                f"Missing image: {path}"
            )

            with Image.open(path) as source:

                image = source.convert("RGB")

                self.assertGreater(image.width, 0)
                self.assertGreater(image.height, 0)

            processed += 1

        self.assertEqual(
            processed,
            EXPECTED_TOTAL_RECORDS
        )

        print(
            f"\nPASS: {processed} historical images are readable."
        )

    # =====================================================
    # TEST 04 - QUERY IMAGE INTEGRITY
    # =====================================================

    def test_04_all_six_query_images_are_readable(self):

        queries = load_query_images()

        self.assertEqual(
            len(queries),
            6
        )

        categories = {
            item["category"]
            for item in queries
        }

        self.assertEqual(
            categories,
            EXPECTED_CATEGORIES
        )

        for item in queries:

            self.assertGreater(
                item["image"].width,
                0
            )

            self.assertGreater(
                item["image"].height,
                0
            )

        print(
            "\nPASS: Six query images are readable."
        )

    # =====================================================
    # TEST 05 - CORRUPTED IMAGE HANDLING
    # =====================================================

    def test_05_corrupted_images_are_rejected(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            corrupt_path = (
                Path(temp_dir) / "corrupted.png"
            )

            corrupt_path.write_bytes(
                b"This is not a valid image file."
            )

            with self.assertRaises(OSError):
                load_image(corrupt_path)

            with self.assertRaises(OSError):
                capture_frame(corrupt_path)

        print(
            "\nPASS: Corrupted images are rejected safely."
        )

    # =====================================================
    # TEST 06 - EMPTY AND MISSING INPUT DIRECTORIES
    # =====================================================

    def test_06_empty_and_missing_input_directories(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            empty_dir = Path(temp_dir) / "empty"

            empty_dir.mkdir()

            with self.assertRaises(RuntimeError):
                discover_images(empty_dir)

            with self.assertRaises(RuntimeError):
                discover_camera_frames(empty_dir)

            missing_dir = Path(temp_dir) / "missing"

            with self.assertRaises(FileNotFoundError):
                discover_images(missing_dir)

            with self.assertRaises(FileNotFoundError):
                discover_camera_frames(missing_dir)

        print(
            "\nPASS: Empty and missing directories handled."
        )

    # =====================================================
    # TEST 07 - UNSUPPORTED FILE HANDLING
    # =====================================================

    def test_07_unsupported_files_are_ignored(self):

        with tempfile.TemporaryDirectory() as temp_dir:

            input_dir = Path(temp_dir)

            (input_dir / "notes.txt").write_text(
                "This is not an image.",
                encoding="utf-8"
            )

            (input_dir / "data.csv").write_text(
                "id,value",
                encoding="utf-8"
            )

            with self.assertRaises(RuntimeError):
                discover_images(input_dir)

            with self.assertRaises(RuntimeError):
                discover_camera_frames(input_dir)

        print(
            "\nPASS: Unsupported files are not treated as images."
        )

    # =====================================================
    # TEST 08 - INVALID BATCH INSPECTION PARAMETERS
    # =====================================================

    def test_08_invalid_batch_top_k_is_rejected(self):

        script = BASE_DIR / "batch_inspect.py"

        result = subprocess.run(
            [
                sys.executable,
                str(script),
                "--top-k",
                "0"
            ],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=30
        )

        self.assertNotEqual(
            result.returncode,
            0
        )

        self.assertIn(
            "--top-k must be at least 1",
            result.stderr
        )

        print(
            "\nPASS: Invalid batch top-k parameter rejected."
        )

    # =====================================================
    # TEST 09 - INVALID CAMERA PARAMETERS
    # =====================================================

    def test_09_invalid_camera_parameters_are_rejected(self):

        script = BASE_DIR / "camera_simulator.py"

        invalid_top_k = subprocess.run(
            [
                sys.executable,
                str(script),
                "--top-k",
                "0"
            ],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=30
        )

        self.assertNotEqual(
            invalid_top_k.returncode,
            0
        )

        self.assertIn(
            "--top-k must be at least 1",
            invalid_top_k.stderr
        )

        invalid_interval = subprocess.run(
            [
                sys.executable,
                str(script),
                "--interval",
                "-1"
            ],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=30
        )

        self.assertNotEqual(
            invalid_interval.returncode,
            0
        )

        self.assertIn(
            "--interval cannot be negative",
            invalid_interval.stderr
        )

        print(
            "\nPASS: Invalid camera parameters rejected."
        )

    # =====================================================
    # TEST 10 - DETECTOR AND CROPPING
    # =====================================================

    def test_10_detector_bbox_and_crop_are_valid(self):

        for rec in self.manifest[:6]:

            image_path = (
                Path(DATA_DIR) / rec["image_path"]
            )

            with Image.open(image_path) as source:
                image = source.convert("RGB")

            detections = detect(
                image,
                fallback_bbox=rec["bbox"]
            )

            self.assertGreater(
                len(detections),
                0
            )

            best = max(
                detections,
                key=lambda item: item.score
            )

            crop = crop_to_defect(
                image,
                best
            )

            self.assertGreater(crop.width, 0)
            self.assertGreater(crop.height, 0)

        print(
            "\nPASS: Detector and cropping tests completed."
        )

    # =====================================================
    # TEST 11 - QDRANT CONNECTION AND POINT COUNT
    # =====================================================

    def test_11_qdrant_connection_and_collection(self):

        self.require_collection()

        count = self.client.count(
            COLLECTION,
            exact=True
        ).count

        self.assertEqual(
            count,
            EXPECTED_TOTAL_RECORDS
        )

        print(
            f"\nPASS: Qdrant connection. "
            f"Indexed points: {count}"
        )

    # =====================================================
    # TEST 12 - MISSING COLLECTION DETECTION
    # =====================================================

    def test_12_nonexistent_collection_is_detected(self):

        self.require_qdrant_connection()

        missing_name = (
            "step12_missing_collection_probe"
        )

        exists = self.client.collection_exists(
            missing_name
        )

        self.assertFalse(
            exists,
            "Unexpected test collection already exists."
        )

        print(
            "\nPASS: Missing collection detected "
            "without creating or deleting collections."
        )

    # =====================================================
    # TEST 13 - QDRANT PAYLOAD INTEGRITY
    # =====================================================

    def test_13_qdrant_payload_matches_manifest(self):

        self.require_collection()

        expected_ids = {
            rec["incident_id"]
            for rec in self.manifest
        }

        actual_records = []

        offset = None

        while True:

            records, offset = self.client.scroll(
                collection_name=COLLECTION,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False
            )

            actual_records.extend(records)

            if offset is None:
                break

        self.assertEqual(
            len(actual_records),
            EXPECTED_TOTAL_RECORDS
        )

        actual_ids = set()

        actual_categories = Counter()

        required_fields = {
            "incident_id",
            "defect_type",
            "status",
            "line_id",
            "image_path",
            "description",
            "severity",
            "root_cause",
            "resolution"
        }

        for point in actual_records:

            payload = point.payload or {}

            self.assertTrue(
                required_fields.issubset(
                    payload.keys()
                )
            )

            incident_id = payload["incident_id"]

            actual_ids.add(incident_id)

            actual_categories[
                payload["defect_type"]
            ] += 1

        self.assertEqual(
            actual_ids,
            expected_ids
        )

        self.assertEqual(
            actual_categories,
            self.category_counts
        )

        print(
            "\nPASS: Qdrant payload matches synthetic manifest."
        )

    # =====================================================
    # TEST 14 - QDRANT CATEGORY FACETS
    # =====================================================

    def test_14_qdrant_facets_match_dataset(self):

        self.require_collection()

        qdrant_categories = qs.facet_counts(
            self.client,
            "defect_type"
        )

        self.assertEqual(
            qdrant_categories,
            dict(self.category_counts)
        )

        qdrant_status = qs.facet_counts(
            self.client,
            "status"
        )

        qdrant_lines = qs.facet_counts(
            self.client,
            "line_id"
        )

        self.assertGreater(
            sum(qdrant_status.values()),
            0
        )

        self.assertGreater(
            sum(qdrant_lines.values()),
            0
        )

        print(
            "\nPASS: Qdrant category, status and line facets validated."
        )

    # =====================================================
    # TEST 15 - CLIP EMBEDDING RELIABILITY
    # =====================================================

    def test_15_embedding_dimension_and_normalization(self):

        queries = load_query_images()

        images = [
            item["image"]
            for item in queries
        ]

        descriptions = [
            item["description"]
            for item in []
        ]

        # Use one valid description per query category.
        from benchmark_step11 import QUERY_DESCRIPTIONS

        descriptions = [
            QUERY_DESCRIPTIONS[item["category"]]
            for item in queries
        ]

        image_vectors = embed_images(images)

        text_vectors = embed_texts(descriptions)

        self.assertEqual(
            len(image_vectors),
            6
        )

        self.assertEqual(
            len(text_vectors),
            6
        )

        for vector in image_vectors:
            self.assertTrue(validate_vector(vector))

        for vector in text_vectors:
            self.assertTrue(validate_vector(vector))

        print(
            "\nPASS: Image and text embeddings are "
            "512-dimensional, finite and normalized."
        )

    # =====================================================
    # TEST 16 - EMPTY SEARCH HANDLING
    # =====================================================

    def test_16_search_without_vectors_returns_empty(self):

        result = qs.search(
            client=None,
            limit=3
        )

        self.assertEqual(
            result,
            []
        )

        print(
            "\nPASS: Search without vectors returns empty results."
        )

    # =====================================================
    # TEST 17 - IMAGE TEXT AND HYBRID SEARCH
    # =====================================================

    def test_17_image_text_hybrid_search(self):

        self.require_collection()

        category = "cap_missing"

        image_vector = self.vector_for(category)

        from benchmark_step11 import QUERY_DESCRIPTIONS

        text_vector = embed_texts([
            QUERY_DESCRIPTIONS[category]
        ])[0]

        image_hits = qs.search(
            self.client,
            image_vec=image_vector,
            limit=3
        )

        text_hits = qs.search(
            self.client,
            text_vec=text_vector,
            limit=3
        )

        hybrid_hits = qs.search(
            self.client,
            image_vec=image_vector,
            text_vec=text_vector,
            limit=3
        )

        for results in [
            image_hits,
            text_hits,
            hybrid_hits
        ]:

            self.assertGreater(
                len(results),
                0
            )

            self.assertLessEqual(
                len(results),
                3
            )

            for hit in results:

                payload = hit.payload or {}

                self.assertIn(
                    "incident_id",
                    payload
                )

                self.assertIn(
                    "defect_type",
                    payload
                )

        print(
            "\nPASS: Image, text and hybrid retrieval are operational."
        )

    # =====================================================
    # TEST 18 - CATEGORY FILTER RELIABILITY
    # =====================================================

    def test_18_category_filter_returns_correct_category(self):

        self.require_collection()

        category = "cap_missing"

        image_vector = self.vector_for(category)

        flt = qs.build_filter(
            defect_types=[category]
        )

        hits = qs.search(
            self.client,
            image_vec=image_vector,
            flt=flt,
            limit=5
        )

        self.assertGreater(
            len(hits),
            0
        )

        for hit in hits:

            self.assertEqual(
                hit.payload.get("defect_type"),
                category
            )

        print(
            "\nPASS: Defect-category filter returns valid results."
        )

    # =====================================================
    # TEST 19 - STATUS FILTER RELIABILITY
    # =====================================================

    def test_19_resolved_status_filter(self):

        self.require_collection()

        image_vector = self.vector_for(
            "cap_missing"
        )

        flt = qs.build_filter(
            status="resolved"
        )

        hits = qs.search(
            self.client,
            image_vec=image_vector,
            flt=flt,
            limit=5
        )

        self.assertGreater(
            len(hits),
            0
        )

        for hit in hits:

            self.assertEqual(
                hit.payload.get("status"),
                "resolved"
            )

        print(
            "\nPASS: Resolved-status filter returns valid results."
        )

    # =====================================================
    # TEST 20 - PRODUCTION LINE FILTER RELIABILITY
    # =====================================================

    def test_20_production_line_filter(self):

        self.require_collection()

        line_id = self.manifest[0]["line_id"]

        image_vector = self.vector_for(
            "cap_missing"
        )

        flt = qs.build_filter(
            line_ids=[line_id]
        )

        hits = qs.search(
            self.client,
            image_vec=image_vector,
            flt=flt,
            limit=5
        )

        self.assertGreater(
            len(hits),
            0
        )

        for hit in hits:

            self.assertEqual(
                hit.payload.get("line_id"),
                line_id
            )

        print(
            f"\nPASS: Production-line filter works for {line_id}."
        )

    # =====================================================
    # TEST 21 - BATCH SEARCH CONSISTENCY
    # =====================================================

    def test_21_batch_search_returns_six_result_groups(self):

        self.require_collection()

        queries = load_query_images()

        images = [
            item["image"]
            for item in queries
        ]

        vectors = embed_images(images)

        batch_results = qs.batch_search(
            self.client,
            vectors,
            limit=3
        )

        self.assertEqual(
            len(batch_results),
            6
        )

        for results in batch_results:

            self.assertLessEqual(
                len(results),
                3
            )

            for hit in results:

                self.assertIn(
                    "incident_id",
                    hit.payload or {}
                )

        print(
            "\nPASS: Batch search returns six valid result groups."
        )

    # =====================================================
    # TEST 22 - BATCH SEARCH FILTER RELIABILITY
    # =====================================================

    def test_22_batch_search_resolved_filter(self):

        self.require_collection()

        queries = load_query_images()

        vectors = embed_images([
            item["image"]
            for item in queries
        ])

        flt = qs.build_filter(
            status="resolved"
        )

        results = qs.batch_search(
            self.client,
            vectors,
            flt=flt,
            limit=3
        )

        self.assertEqual(
            len(results),
            6
        )

        for query_results in results:

            for hit in query_results:

                self.assertEqual(
                    hit.payload.get("status"),
                    "resolved"
                )

        print(
            "\nPASS: Batch search shared status filter validated."
        )

    # =====================================================
    # TEST 23 - STEP 8 REPORT VALIDATION
    # =====================================================

    def test_23_batch_inspection_reports_are_valid(self):

        json_path = (
            REPORT_DIR
            / "batch_inspection"
            / "batch_inspection.json"
        )

        csv_path = (
            REPORT_DIR
            / "batch_inspection"
            / "batch_inspection.csv"
        )

        self.assertTrue(json_path.is_file())
        self.assertTrue(csv_path.is_file())

        with json_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            report = json.load(file)

        self.assertEqual(
            report["summary"]["images_processed"],
            6
        )

        self.assertEqual(
            report["summary"]["images_skipped"],
            0
        )

        with csv_path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)
            rows = list(reader)

        self.assertGreater(
            len(rows),
            0
        )

        print(
            "\nPASS: Step 8 JSON and CSV reports are valid."
        )

    # =====================================================
    # TEST 24 - STEP 10 CAMERA REPORT VALIDATION
    # =====================================================

    def test_24_camera_simulation_reports_are_valid(self):

        json_path = (
            REPORT_DIR
            / "camera_simulation"
            / "camera_events.json"
        )

        csv_path = (
            REPORT_DIR
            / "camera_simulation"
            / "camera_events.csv"
        )

        self.assertTrue(json_path.is_file())
        self.assertTrue(csv_path.is_file())

        with json_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            report = json.load(file)

        self.assertEqual(
            report["summary"]["frames_processed"],
            6
        )

        self.assertEqual(
            report["summary"]["frames_skipped"],
            0
        )

        events = report["camera_events"]

        self.assertEqual(
            len(events),
            6
        )

        for event in events:

            self.assertEqual(
                event["camera_id"],
                report["camera_id"]
            )

            self.assertIsNotNone(
                event["captured_at"]
            )

        with csv_path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            rows = list(
                csv.DictReader(file)
            )

        self.assertGreater(
            len(rows),
            0
        )

        print(
            "\nPASS: Step 10 camera JSON and CSV reports are valid."
        )

    # =====================================================
    # TEST 25 - STEP 11 BENCHMARK REPORT VALIDATION
    # =====================================================

    def test_25_benchmark_reports_are_valid(self):

        json_path = (
            REPORT_DIR
            / "benchmark"
            / "benchmark_summary.json"
        )

        csv_path = (
            REPORT_DIR
            / "benchmark"
            / "benchmark_results.csv"
        )

        self.assertTrue(json_path.is_file())
        self.assertTrue(csv_path.is_file())

        with json_path.open(
            "r",
            encoding="utf-8"
        ) as file:

            report = json.load(file)

        self.assertEqual(
            report["dataset"]["historical_points"],
            EXPECTED_TOTAL_RECORDS
        )

        self.assertEqual(
            report["dataset"]["query_images"],
            6
        )

        expected_modes = {
            "image",
            "text",
            "hybrid",
            "image_batch"
        }

        self.assertEqual(
            set(report["accuracy"].keys()),
            expected_modes
        )

        for mode in expected_modes:

            metrics = report["accuracy"][mode]["macro_average"]

            for name, value in metrics.items():

                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

        with csv_path.open(
            "r",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            rows = list(
                csv.DictReader(file)
            )

        self.assertGreater(
            len(rows),
            0
        )

        print(
            "\nPASS: Step 11 JSON and CSV benchmark reports are valid."
        )


# ---------------------------------------------------------
# 4. RUN TEST SUITE
# ---------------------------------------------------------

if __name__ == "__main__":

    unittest.main(
        verbosity=2
    )

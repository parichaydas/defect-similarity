
"""
STEP 11 - ACCURACY AND PERFORMANCE BENCHMARK

Project:
    Visual Quality Inspection and Defect Intelligence

Dataset:
    144 historical synthetic incidents
    6 synthetic query images
    6 defect categories

Retrieval modes:
    1. Image-only search
    2. Text-only search
    3. Hybrid image + text RRF search
    4. Batch image search

Accuracy metrics:
    Precision@K
    Recall@K
    Hit@K
    MRR@K
    nDCG@K

Performance metrics:
    Image embedding latency
    Text embedding latency
    Image search latency
    Text search latency
    Hybrid search latency
    Batch search latency
    Batch throughput

Output:
    reports/benchmark/benchmark_summary.json
    reports/benchmark/benchmark_results.csv

Usage:
    python benchmark_step11.py
    python benchmark_step11.py --top-k 5 --repeats 3
"""

import argparse
import csv
import json
import math
import statistics
import time

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

import qdrant_store as qs

from config import COLLECTION, DATA_DIR
from embeddings import embed_images, embed_texts


# ---------------------------------------------------------
# 1. SYNTHETIC QUERY DESCRIPTIONS
# ---------------------------------------------------------

# These descriptions follow the six defect categories
# used by the project's synthetic data generator.

QUERY_DESCRIPTIONS = {
    "cap_missing":
        "Bottle with missing cap, open neck exposed on conveyor",

    "cap_tilted":
        "Cap sitting tilted on the bottle neck, not fully threaded",

    "seal_failure":
        "Seal failure: cap gap with liquid leaking down the bottle neck",

    "label_misaligned":
        "Label applied crooked and shifted downward on the bottle",

    "contamination":
        "Dark particles contaminating the liquid inside the bottle",

    "glass_damage":
        "Cracked glass body with visible fracture line and chipped edge",
}

SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg"
}

RETRIEVAL_MODES = [
    "image",
    "text",
    "hybrid",
    "image_batch"
]


# ---------------------------------------------------------
# 2. DATA LOADING
# ---------------------------------------------------------

def load_manifest():
    """Load historical synthetic incident metadata."""

    manifest_path = Path(DATA_DIR) / "manifest.json"

    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    with manifest_path.open(
        "r",
        encoding="utf-8"
    ) as file:
        manifest = json.load(file)

    if not isinstance(manifest, list) or not manifest:
        raise ValueError(
            "Manifest must contain a non-empty list."
        )

    return manifest


def discover_queries(query_dir):
    """Load all six labelled synthetic query images."""

    if not query_dir.exists():
        raise FileNotFoundError(
            f"Query directory not found: {query_dir}"
        )

    image_paths = sorted(
        path
        for path in query_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_paths:
        raise RuntimeError(
            "No synthetic query images found."
        )

    queries = []
    found_categories = set()

    for path in image_paths:

        category = path.stem.lower()

        if category not in QUERY_DESCRIPTIONS:
            raise ValueError(
                f"Unknown query category: {category}"
            )

        if category in found_categories:
            raise ValueError(
                f"Duplicate query category: {category}"
            )

        with Image.open(path) as source:
            image = source.convert("RGB")

        queries.append({
            "query_image": path.name,
            "category": category,
            "image": image,
            "description": QUERY_DESCRIPTIONS[category],
        })

        found_categories.add(category)

    missing = set(QUERY_DESCRIPTIONS) - found_categories

    if missing:
        raise RuntimeError(
            f"Missing synthetic query categories: {sorted(missing)}"
        )

    if len(queries) != len(QUERY_DESCRIPTIONS):
        raise RuntimeError(
            "Expected exactly six synthetic query images."
        )

    return queries


# ---------------------------------------------------------
# 3. LATENCY HELPERS
# ---------------------------------------------------------

def percentile(values, percent):
    """Calculate the nearest-rank percentile."""

    if not values:
        return 0.0

    ordered = sorted(values)

    rank = max(
        1,
        math.ceil(percent / 100.0 * len(ordered))
    )

    return ordered[min(rank - 1, len(ordered) - 1)]


def timing_summary(values):
    """Summarize latency measurements in milliseconds."""

    if not values:
        return {
            "samples": 0,
            "mean_ms": 0.0,
            "median_ms": 0.0,
            "p95_ms": 0.0,
            "min_ms": 0.0,
            "max_ms": 0.0,
        }

    return {
        "samples": len(values),
        "mean_ms": round(
            statistics.mean(values), 3
        ),
        "median_ms": round(
            statistics.median(values), 3
        ),
        "p95_ms": round(
            percentile(values, 95), 3
        ),
        "min_ms": round(min(values), 3),
        "max_ms": round(max(values), 3),
    }


# ---------------------------------------------------------
# 4. CORRECT RETRIEVAL ACCURACY CALCULATION
# ---------------------------------------------------------

def evaluate_query(
    expected_category,
    hits,
    relevant_count,
    top_k
):
    """
    Evaluate search results against synthetic ground truth.

    A retrieved result is relevant if its defect_type
    matches the query image's known category.

    The nDCG calculation uses rank positions starting at 1.
    """

    selected_hits = hits[:top_k]

    relevance = []

    for hit in selected_hits:

        payload = hit.payload or {}

        is_relevant = (
            payload.get("defect_type") == expected_category
        )

        relevance.append(is_relevant)

    correct = sum(relevance)

    # Precision@K: relevant results / K.
    precision = correct / top_k

    # Recall@K: relevant retrieved / all relevant
    # historical incidents in the synthetic manifest.
    recall = (
        correct / relevant_count
        if relevant_count > 0
        else 0.0
    )

    # Hit@K: at least one relevant result.
    hit_rate = (
        1.0 if correct > 0 else 0.0
    )

    # MRR@K: reciprocal rank of first relevant result.
    first_relevant_rank = next(
        (
            rank
            for rank, relevant in enumerate(
                relevance,
                start=1
            )
            if relevant
        ),
        None
    )

    mrr = (
        1.0 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    # DCG@K: rank-discounted relevance.
    # The first position has rank 1.
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, relevant in enumerate(
            relevance,
            start=1
        )
        if relevant
    )

    # Ideal DCG: all relevant documents ranked first.
    ideal_count = min(
        top_k,
        relevant_count
    )

    ideal_dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(
            1,
            ideal_count + 1
        )
    )

    # nDCG@K.
    ndcg = (
        dcg / ideal_dcg
        if ideal_dcg > 0
        else 0.0
    )

    return {
        "correct_matches": correct,
        "result_count": len(selected_hits),
        "precision_at_k": round(precision, 4),
        "recall_at_k": round(recall, 4),
        "hit_at_k": round(hit_rate, 4),
        "mrr_at_k": round(mrr, 4),
        "ndcg_at_k": round(ndcg, 4),
    }


# ---------------------------------------------------------
# 5. METRIC AGGREGATION
# ---------------------------------------------------------

def average_metrics(query_metrics):
    """Calculate macro-average metrics across six queries."""

    metric_names = [
        "precision_at_k",
        "recall_at_k",
        "hit_at_k",
        "mrr_at_k",
        "ndcg_at_k",
    ]

    summary = {}

    for name in metric_names:

        values = [
            item[name]
            for item in query_metrics
        ]

        summary[name] = round(
            statistics.mean(values),
            4
        ) if values else 0.0

    return summary


# ---------------------------------------------------------
# 6. QDRANT RESULT CONVERSION
# ---------------------------------------------------------

def convert_hit(hit, rank, expected_category):
    """Convert a Qdrant point into a report-friendly record."""

    payload = hit.payload or {}

    retrieved_category = payload.get("defect_type")

    return {
        "rank": rank,
        "incident_id": payload.get("incident_id"),
        "retrieved_category": retrieved_category,
        "similarity_score": round(
            float(hit.score), 5
        ),
        "category_correct": (
            retrieved_category == expected_category
        ),
        "status": payload.get("status"),
        "line_id": payload.get("line_id"),
        "severity": payload.get("severity"),
    }


# ---------------------------------------------------------
# 7. MAIN BENCHMARK
# ---------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark synthetic defect retrieval accuracy "
            "and Qdrant performance."
        )
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of historical results evaluated."
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Timing repetitions per operation."
    )

    parser.add_argument(
        "--query-dir",
        default=str(Path(DATA_DIR) / "queries"),
        help="Synthetic query image directory."
    )

    parser.add_argument(
        "--output-dir",
        default="reports/benchmark",
        help="Benchmark report output directory."
    )

    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    if args.repeats < 1:
        parser.error("--repeats must be at least 1.")

    query_dir = Path(args.query_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 72)
    print("STEP 11 - ACCURACY AND PERFORMANCE BENCHMARK")
    print("=" * 72)

    # -----------------------------------------------------
    # A. Validate manifest and Qdrant.
    # -----------------------------------------------------

    manifest = load_manifest()

    category_counts = Counter(
        rec["defect_type"]
        for rec in manifest
    )

    client = qs.get_client()

    if not client.collection_exists(COLLECTION):
        raise RuntimeError(
            f"Collection not found: {COLLECTION}"
        )

    indexed_count = client.count(
        COLLECTION,
        exact=True
    ).count

    if indexed_count != len(manifest):
        raise RuntimeError(
            f"Data mismatch: manifest={len(manifest)}, "
            f"Qdrant={indexed_count}"
        )

    queries = discover_queries(query_dir)

    for query in queries:

        category = query["category"]

        if category_counts.get(category, 0) == 0:
            raise RuntimeError(
                f"No relevant historical incidents for {category}"
            )

    print(f"Collection: {COLLECTION}")
    print(f"Historical points: {indexed_count}")
    print(f"Query images: {len(queries)}")
    print(f"Defect categories: {len(category_counts)}")
    print(f"Top K: {args.top_k}")
    print(f"Timing repetitions: {args.repeats}")

    print("\nHistorical category distribution:")

    for category, count in sorted(category_counts.items()):
        print(f"{category:<20}: {count}")

    # -----------------------------------------------------
    # B. Warm up CLIP and Qdrant.
    # Warm-up operations are excluded from timing results.
    # -----------------------------------------------------

    print("\n" + "=" * 72)
    print("MODEL AND SEARCH WARM-UP")
    print("=" * 72)

    first_query = queries[0]

    warm_image_vector = embed_images([
        first_query["image"]
    ])[0]

    warm_text_vector = embed_texts([
        first_query["description"]
    ])[0]

    # Warm up all individual retrieval modes.
    qs.search(
        client,
        image_vec=warm_image_vector,
        limit=args.top_k
    )

    qs.search(
        client,
        text_vec=warm_text_vector,
        limit=args.top_k
    )

    qs.search(
        client,
        image_vec=warm_image_vector,
        text_vec=warm_text_vector,
        limit=args.top_k
    )

    qs.batch_search(
        client,
        [warm_image_vector],
        limit=args.top_k
    )

    print("Warm-up completed.")

    # -----------------------------------------------------
    # C. Image and text embedding benchmark.
    # -----------------------------------------------------

    print("\n" + "=" * 72)
    print("EMBEDDING BENCHMARK")
    print("=" * 72)

    image_vectors = {}
    text_vectors = {}

    image_embedding_times = []
    text_embedding_times = []

    for query in queries:

        category = query["category"]

        for _ in range(args.repeats):

            # Image embedding.
            started = time.perf_counter()

            image_vector = embed_images([
                query["image"]
            ])[0]

            elapsed = (
                time.perf_counter() - started
            ) * 1000

            image_embedding_times.append(elapsed)

            # Text embedding.
            started = time.perf_counter()

            text_vector = embed_texts([
                query["description"]
            ])[0]

            elapsed = (
                time.perf_counter() - started
            ) * 1000

            text_embedding_times.append(elapsed)

        # Keep vectors for retrieval benchmarking.
        image_vectors[category] = image_vector
        text_vectors[category] = text_vector

        print(
            f"Completed embeddings: {category}"
        )

    # -----------------------------------------------------
    # D. Individual Qdrant retrieval benchmark.
    # -----------------------------------------------------

    print("\n" + "=" * 72)
    print("INDIVIDUAL RETRIEVAL BENCHMARK")
    print("=" * 72)

    search_times = {
        "image": [],
        "text": [],
        "hybrid": [],
    }

    query_hits = {
        mode: {}
        for mode in RETRIEVAL_MODES
    }

    for query in queries:

        category = query["category"]

        image_vector = image_vectors[category]
        text_vector = text_vectors[category]

        for _ in range(args.repeats):

            # IMAGE-ONLY SEARCH.
            started = time.perf_counter()

            image_hits = qs.search(
                client,
                image_vec=image_vector,
                limit=args.top_k
            )

            elapsed = (
                time.perf_counter() - started
            ) * 1000

            search_times["image"].append(elapsed)

            query_hits["image"][category] = image_hits

            # TEXT-ONLY SEARCH.
            started = time.perf_counter()

            text_hits = qs.search(
                client,
                text_vec=text_vector,
                limit=args.top_k
            )

            elapsed = (
                time.perf_counter() - started
            ) * 1000

            search_times["text"].append(elapsed)

            query_hits["text"][category] = text_hits

            # HYBRID RRF SEARCH.
            started = time.perf_counter()

            hybrid_hits = qs.search(
                client,
                image_vec=image_vector,
                text_vec=text_vector,
                limit=args.top_k
            )

            elapsed = (
                time.perf_counter() - started
            ) * 1000

            search_times["hybrid"].append(elapsed)

            query_hits["hybrid"][category] = hybrid_hits

        print(
            f"Completed retrieval tests: {category}"
        )

    # -----------------------------------------------------
    # E. Batch Qdrant retrieval benchmark.
    # -----------------------------------------------------

    print("\n" + "=" * 72)
    print("BATCH RETRIEVAL BENCHMARK")
    print("=" * 72)

    all_image_vectors = [
        image_vectors[query["category"]]
        for query in queries
    ]

    batch_times = []
    batch_results = None

    for _ in range(args.repeats):

        started = time.perf_counter()

        batch_results = qs.batch_search(
            client,
            all_image_vectors,
            limit=args.top_k
        )

        elapsed = (
            time.perf_counter() - started
        ) * 1000

        batch_times.append(elapsed)

    if len(batch_results) != len(queries):
        raise RuntimeError(
            "Qdrant batch result count mismatch."
        )

    for query, hits in zip(queries, batch_results):

        category = query["category"]

        query_hits["image_batch"][category] = hits

    print(
        f"Completed batch search for {len(queries)} images."
    )

    # -----------------------------------------------------
    # F. Accuracy evaluation.
    # -----------------------------------------------------

    print("\n" + "=" * 72)
    print("RETRIEVAL ACCURACY EVALUATION")
    print("=" * 72)

    accuracy_summary = {}
    per_query_results = {}
    csv_rows = []

    for mode in RETRIEVAL_MODES:

        mode_metrics = []

        print(f"\nMODE: {mode.upper()}")

        for query in queries:

            category = query["category"]

            hits = query_hits[mode][category]

            relevant_count = category_counts[category]

            metrics = evaluate_query(
                expected_category=category,
                hits=hits,
                relevant_count=relevant_count,
                top_k=args.top_k
            )

            mode_metrics.append(metrics)

            match_records = [
                convert_hit(
                    hit,
                    rank,
                    category
                )
                for rank, hit in enumerate(
                    hits[:args.top_k],
                    start=1
                )
            ]

            per_query_results[
                f"{mode}:{category}"
            ] = {
                "query_image": query["query_image"],
                "ground_truth_category": category,
                "relevant_historical_incidents": relevant_count,
                "metrics": metrics,
                "matches": match_records
            }

            top_category = (
                match_records[0]["retrieved_category"]
                if match_records
                else "NO_RESULT"
            )

            print(
                f"{category:<20} "
                f"correct={metrics['correct_matches']}/"
                f"{args.top_k} | "
                f"top1={top_category}"
            )

            for record in match_records:

                csv_rows.append({
                    "retrieval_mode": mode,
                    "query_image": query["query_image"],
                    "ground_truth_category": category,
                    **record
                })

        accuracy_summary[mode] = {
            "queries_evaluated": len(mode_metrics),
            "macro_average": average_metrics(mode_metrics)
        }

    # -----------------------------------------------------
    # G. Performance evaluation.
    # -----------------------------------------------------

    image_embedding_stats = timing_summary(
        image_embedding_times
    )

    text_embedding_stats = timing_summary(
        text_embedding_times
    )

    search_stats = {
        mode: timing_summary(values)
        for mode, values in search_times.items()
    }

    batch_stats = timing_summary(batch_times)

    mean_batch_latency = statistics.mean(batch_times)

    # Batch throughput is calculated for the Qdrant
    # batch-search operation only, excluding embeddings.
    batch_throughput = (
        len(queries) / (mean_batch_latency / 1000)
        if mean_batch_latency > 0
        else 0.0
    )

    amortized_batch_latency = (
        mean_batch_latency / len(queries)
    )

    performance_summary = {
        "warmup_excluded": True,
        "timing_repetitions": args.repeats,

        "image_embedding": image_embedding_stats,
        "text_embedding": text_embedding_stats,

        "image_search": search_stats["image"],
        "text_search": search_stats["text"],
        "hybrid_search": search_stats["hybrid"],

        "batch_image_search": {
            **batch_stats,
            "queries_per_batch": len(queries),
            "amortized_ms_per_query": round(
                amortized_batch_latency, 3
            ),
            "throughput_queries_per_second": round(
                batch_throughput, 3
            )
        }
    }

    # -----------------------------------------------------
    # H. Save JSON report.
    # -----------------------------------------------------

    report = {
        "project": (
            "Visual Quality Inspection and Defect Intelligence"
        ),
        "step": 11,
        "benchmark_type": "Synthetic retrieval benchmark",

        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "collection": COLLECTION,

        "dataset": {
            "historical_points": indexed_count,
            "query_images": len(queries),
            "categories": dict(category_counts),

            "ground_truth_method": (
                "Query image filename is matched against "
                "the historical manifest defect_type field."
            )
        },

        "configuration": {
            "top_k": args.top_k,
            "repetitions": args.repeats,
            "query_directory": str(query_dir)
        },

        "accuracy": accuracy_summary,

        "performance": performance_summary,

        "per_query_results": per_query_results
    }

    json_path = output_dir / "benchmark_summary.json"

    json_path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    # -----------------------------------------------------
    # I. Save CSV report.
    # -----------------------------------------------------

    csv_path = output_dir / "benchmark_results.csv"

    csv_fields = [
        "retrieval_mode",
        "query_image",
        "ground_truth_category",
        "rank",
        "incident_id",
        "retrieved_category",
        "similarity_score",
        "category_correct",
        "status",
        "line_id",
        "severity"
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_fields
        )

        writer.writeheader()
        writer.writerows(csv_rows)

    # -----------------------------------------------------
    # J. Final accuracy table.
    # -----------------------------------------------------

    print("\n" + "=" * 100)
    print("FINAL RETRIEVAL ACCURACY")
    print("=" * 100)

    print(
        f"{'Mode':<15}"
        f"{'Precision@K':>14}"
        f"{'Recall@K':>12}"
        f"{'Hit@K':>10}"
        f"{'MRR@K':>10}"
        f"{'nDCG@K':>10}"
    )

    for mode, data in accuracy_summary.items():

        metrics = data["macro_average"]

        print(
            f"{mode:<15}"
            f"{metrics['precision_at_k']:>14.4f}"
            f"{metrics['recall_at_k']:>12.4f}"
            f"{metrics['hit_at_k']:>10.4f}"
            f"{metrics['mrr_at_k']:>10.4f}"
            f"{metrics['ndcg_at_k']:>10.4f}"
        )

    # -----------------------------------------------------
    # K. Final performance table.
    # -----------------------------------------------------

    print("\n" + "=" * 72)
    print("FINAL PERFORMANCE SUMMARY")
    print("=" * 72)

    print(
        f"Image embedding mean (ms): "
        f"{image_embedding_stats['mean_ms']}"
    )

    print(
        f"Text embedding mean (ms): "
        f"{text_embedding_stats['mean_ms']}"
    )

    print(
        f"Image search mean (ms): "
        f"{search_stats['image']['mean_ms']}"
    )

    print(
        f"Text search mean (ms): "
        f"{search_stats['text']['mean_ms']}"
    )

    print(
        f"Hybrid search mean (ms): "
        f"{search_stats['hybrid']['mean_ms']}"
    )

    print(
        f"Batch search total mean (ms): "
        f"{batch_stats['mean_ms']}"
    )

    print(
        f"Batch amortized latency (ms/query): "
        f"{round(amortized_batch_latency, 3)}"
    )

    print(
        f"Batch throughput (queries/second): "
        f"{round(batch_throughput, 3)}"
    )

    # -----------------------------------------------------
    # L. Final report locations.
    # -----------------------------------------------------

    print("\nGenerated reports:")

    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")

    print("\n" + "=" * 72)
    print("SUCCESS: STEP 11 BENCHMARK COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    main()

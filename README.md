# Visual Defect Intelligence Using Qdrant

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/downloads/)
[![Qdrant v1.20.1](https://img.shields.io/badge/Qdrant-v1.20.1-dc244c.svg)](https://qdrant.tech/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40%2B-ff4b4b.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **Visual Quality Inspection and Defect Intelligence** system powered by **Qdrant 1.20.1**, **CLIP (`clip-ViT-B-32`)**, and **Streamlit**. It detects manufacturing defects on bottle inspection frames, embeds both defect crops and incident descriptions into a shared 512-dimensional multimodal vector space, and retrieves visually similar historical incidents along with their root causes and proven resolutions.

---

## Architecture

```text
Industrial Camera / Images (camera_simulator.py / batch_inspect.py)
        │
        ▼
Defect Detector (detector.py)
  ├─ Custom YOLO weights (YOLO_WEIGHTS, optional)
  ├─ Manifest bounding-box fallback (data/manifest.json)
  └─ Full-frame fallback
        │
        ▼
Multimodal Embeddings (embeddings.py — clip-ViT-B-32, 512-d L2-normalized)
  ├─ "image" vector       ──► Qdrant TURBO8  (Cold tier)
  └─ "description" vector ──► Qdrant TURBO16 (Cold tier)
        │
        ▼
Qdrant 1.20.1 Vector Engine (qdrant_store.py)
  ├─ Image-to-Image, Text-to-Image, and Hybrid RRF (Prefetch + Fusion.RRF)
  ├─ Shared-Filter Batch Search (query_batch_points)
  └─ Keyword & Datetime Payload Indexes + Facet Analytics
        │
        ▼
Interfaces & Reporting
  ├─ Streamlit Dashboard (app.py)
  ├─ CLI Demo Walkthrough (demo.py)
  ├─ Batch Inspection & Camera Simulation Reports (reports/)
  └─ Benchmark & Reliability Test Suite (benchmark_step11.py, test_reliability_step12.py)
```

---

## Qdrant 1.20.1 Features Demonstrated

| Feature | Implementation | Details |
|---|---|---|
| **Turbo8 / Turbo16 Quantization** | `qdrant_store.create_collection` | `image` named vector uses `TURBO8` (4x smaller than float32); `description` named vector uses `TURBO16` (2x smaller than float32). |
| **Cold-Storage Memory Tier** | `qdrant_store.create_collection` | Vectors and payloads are stored in `Memory.COLD` (disk-backed archive tier) while HNSW graphs remain `Memory.CACHED` for fast retrieval. Toggle via `COLD_STORAGE=false`. |
| **Multimodal Hybrid Search (RRF)** | `qdrant_store.search` | Uses `Prefetch` branches across `image` and `description` named vectors fused with `models.Fusion.RRF`. |
| **Batch Search with Shared Filter** | `qdrant_store.batch_search` | Executes `query_batch_points` with a single shared `Filter` across multiple query images in one round-trip. |
| **Payload Indexes & Facets** | `qdrant_store.create_collection`, `facet_counts` | Keyword indexes on `defect_type`, `status`, `line_id`, `product`, `severity` and a `DATETIME` index on `timestamp`, powering instant filtering and `client.facet()` counts. |

---

## Defect Categories

The synthetic dataset (`generate_sample_data.py`) generates **144 historical incidents** (24 per category) across 3 production lines (`L1`, `L2`, `L3`) plus **6 query images**:

| Defect Type | Default Severity | Example Root Cause |
|---|---|---|
| `cap_missing` | `high` | Capper chuck jam / empty cap hopper |
| `cap_tilted` | `medium` | Cap chute misalignment |
| `seal_failure` | `critical` | Insufficient capping torque / worn liner |
| `label_misaligned` | `low` | Labeler sensor offset |
| `contamination` | `critical` | Filler nozzle residue |
| `glass_damage` | `high` | Conveyor pinch point |

---

## Quick Start

### 1. Start Qdrant v1.20.1
```bash
docker compose up -d
```
Qdrant will be available at `http://localhost:16436` (REST) and `localhost:16437` (gRPC), as configured in `docker-compose.yml` and `config.py`.

### 2. Set Up Python Environment
```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 3. Generate Data & Ingest into Qdrant
```bash
python generate_sample_data.py     # Generates 144 synthetic incidents + 6 query images in data/
python setup_qdrant.py             # Creates and inspects the Qdrant collection schema
python ingest.py --recreate        # Detects/crops defects, computes CLIP embeddings, upserts points
```

### 4. Run the Dashboard or CLI Demo
```bash
# Interactive Streamlit Dashboard
streamlit run app.py

# Terminal walkthrough of 4 core retrieval scenarios
python demo.py
```

---

## Additional Workflows

### Batch Defect Inspection
Inspect a folder of incoming defect images against Qdrant using `query_batch_points` and export JSON/CSV reports:
```bash
python batch_inspect.py
# Output: reports/batch_inspection/batch_inspection.{json,csv}
```

### Simulated Industrial Camera Stream
Simulate sequential frame capture from `data/camera_input/` with camera IDs, frame numbers, and UTC timestamps:
```bash
python camera_simulator.py
# Output: reports/camera_simulation/camera_events.{json,csv}
```

### Accuracy & Latency Benchmark
Evaluate Image-only, Text-only, Hybrid RRF, and Batch search modes (`Precision@K`, `Recall@K`, `Hit@K`, `MRR@K`, `nDCG@K`, and latency):
```bash
python benchmark_step11.py --top-k 5 --repeats 3
# Output: reports/benchmark/benchmark_summary.json & benchmark_results.csv
```

Recorded benchmark results (`top_k=5`, 144 historical points, 6 queries, 3 repetitions):

| Retrieval Mode | Hit@5 | MRR@5 | Precision@5 | Mean Search Latency |
|---|---:|---:|---:|---:|
| Image-only | 0.5000 | 0.3889 | 0.4000 | 13.44 ms |
| Text-only | 1.0000 | 0.9167 | 0.7333 | 16.74 ms |
| Hybrid (RRF) | 1.0000 | 0.9167 | 0.6000 | 15.99 ms |
| Batch Image (6 queries) | 0.5000 | 0.3889 | 0.4000 | 12.49 ms total (2.08 ms/query, 480.6 qps) |

### Validation & Reliability Test Suite
```bash
python validate_dataset.py
python validate_embeddings.py
python validate_detector.py
python validate_search.py
python -m unittest -v test_reliability_step12.py
```

---

## Configuration

Copy `.env.example` to `.env` (or export environment variables directly) to customize settings:

| Variable | Default | Description |
|---|---|---|
| `QDRANT_URL` | `http://localhost:16436` | Qdrant REST endpoint |
| `QDRANT_API_KEY` | *(unset)* | API key for Qdrant Cloud |
| `COLLECTION` | `defect_incidents` | Qdrant collection name |
| `DATA_DIR` | `data` | Directory containing images and `manifest.json` |
| `EMBED_MODEL` | `clip-ViT-B-32` | `sentence-transformers` multimodal CLIP model |
| `COLD_STORAGE` | `true` | Store vectors in Qdrant `Memory.COLD` (`true`) or `Memory.CACHED` (`false`) |
| `YOLO_WEIGHTS` | *(unset)* | Optional path to custom Ultralytics YOLO `.pt` weights |
| `YOLO_CONF` | `0.25` | YOLO confidence threshold |
| `YOLO_IMGSZ` | `640` | YOLO inference image size |

---

## Repository Structure

```text
.
├── app.py                        # Streamlit Visual Defect Intelligence dashboard
├── batch_inspect.py              # Batch defect inspection & JSON/CSV report generator
├── benchmark_step11.py           # Retrieval accuracy & latency benchmark suite
├── camera_simulator.py           # Simulated industrial camera frame capture & search
├── config.py                     # Central environment-driven configuration
├── demo.py                       # 4-scenario CLI walkthrough
├── detector.py                   # Defect detection & cropping (YOLO / manifest / full-frame)
├── docker-compose.yml            # Qdrant v1.20.1 container setup
├── embeddings.py                 # CLIP (clip-ViT-B-32) image & text encoder
├── generate_sample_data.py       # Synthetic amber-bottle defect dataset generator
├── ingest.py                     # Detect -> crop -> embed -> upsert pipeline
├── qdrant_store.py               # Qdrant collection schema, filters, search, batch, facets
├── setup_qdrant.py               # Qdrant collection creation & inspection script
├── test_reliability_step12.py    # 20-test reliability & integration suite (unittest)
├── validate_dataset.py           # Dataset & manifest integrity checks
├── validate_detector.py          # Detector & bounding-box crop validation + previews
├── validate_embeddings.py        # CLIP embedding shape, finiteness & L2-norm checks
├── validate_search.py            # Search, filter & batch query validation
├── data/camera_input/            # Sample input frames for camera_simulator.py
├── reports/                      # Sample batch inspection, camera & benchmark reports
├── requirements.txt              # Python dependencies
├── .env.example                  # Environment variable template
├── .gitignore                    # Excludes qdrant_storage/, generated images, venv, caches
└── LICENSE                       # MIT License
```

---

## Notes on Extending to Production

* **Real Camera Frames**: Replace `data/images/` and `data/manifest.json` with real inspection frames and metadata; the ingestion and search pipeline remains unchanged.
* **Custom Defect Detector**: Install `ultralytics>=8.3` and set `YOLO_WEIGHTS=path/to/best.pt` so `detector.py` crops tightly around detected defects before embedding.
* **Fine-Tuned Embeddings**: Swap `EMBED_MODEL` in `config.py` (and update `DIM` if needed), then re-run `python ingest.py --recreate`.

---

## License

This project is licensed under the [MIT License](LICENSE).

"""Central configuration. Override any value with an environment variable."""
import os
from pathlib import Path

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:16436")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION = os.getenv("COLLECTION", "defect_incidents")

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))

# CLIP maps images AND text into the same 512-d space -> one model feeds both vectors.
MODEL_NAME = os.getenv("EMBED_MODEL", "clip-ViT-B-32")
DIM = 512

# Archive-style collection: keep vectors on disk ("cold" memory tier) and rely on the
# compact turbo8/turbo16 encodings to keep cold reads small and fast.
COLD_STORAGE = os.getenv("COLD_STORAGE", "true").lower() == "true"

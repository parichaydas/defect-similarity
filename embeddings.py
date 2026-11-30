"""Image / text embeddings (CLIP via sentence-transformers). Vectors are L2-normalised."""
from functools import lru_cache

from PIL import Image
from sentence_transformers import SentenceTransformer

from config import MODEL_NAME


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def embed_images(images: list[Image.Image]) -> list[list[float]]:
    images = [im.convert("RGB") for im in images]
    return _model().encode(images, batch_size=32, normalize_embeddings=True).tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    return _model().encode(texts, batch_size=64, normalize_embeddings=True).tolist()

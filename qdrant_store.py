"""All Qdrant 1.20 logic lives here.

Features used
-------------
* turbo8  datatype  -> "image" vector        (4x smaller than float32)
* turbo16 datatype  -> "description" vector  (2x smaller than float32, ~float32 recall)
* Memory tiers      -> vectors in the "cold" tier for cheap archive storage
* Multi-vector      -> two named vectors per point, fused with RRF via prefetch
* Batch search      -> query_batch_points with ONE shared filter
"""
from qdrant_client import QdrantClient, models

from config import COLD_STORAGE, COLLECTION, DIM, QDRANT_API_KEY, QDRANT_URL

KEYWORD_FIELDS = ["defect_type", "status", "line_id", "product", "severity"]


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY, timeout=60)


def create_collection(client: QdrantClient, recreate: bool = False) -> None:
    if recreate and client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    if client.collection_exists(COLLECTION):
        return

    vec_tier = models.Memory.COLD if COLD_STORAGE else models.Memory.CACHED
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config={
            "image": models.VectorParams(
                size=DIM, distance=models.Distance.COSINE,
                datatype=models.Datatype.TURBO8, memory=vec_tier,
            ),
            "description": models.VectorParams(
                size=DIM, distance=models.Distance.COSINE,
                datatype=models.Datatype.TURBO16, memory=vec_tier,
            ),
        },
        hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100, memory=models.Memory.CACHED),
        payload=models.PayloadStorageParams(memory=models.Memory.COLD),
    )
    for field in KEYWORD_FIELDS:
        client.create_payload_index(COLLECTION, field, models.PayloadSchemaType.KEYWORD)
    client.create_payload_index(COLLECTION, "timestamp", models.PayloadSchemaType.DATETIME)


def build_filter(defect_types=None, status=None, line_ids=None) -> models.Filter | None:
    must = []
    if defect_types:
        must.append(models.FieldCondition(key="defect_type", match=models.MatchAny(any=list(defect_types))))
    if status:
        must.append(models.FieldCondition(key="status", match=models.MatchValue(value=status)))
    if line_ids:
        must.append(models.FieldCondition(key="line_id", match=models.MatchAny(any=list(line_ids))))
    return models.Filter(must=must) if must else None


def search(client, image_vec=None, text_vec=None, flt=None, limit=6):
    """Image-only, text-only, or hybrid multi-vector search.

    Prefetch branches (CLIP shares one space, so cross-modal queries work):
      image_vec -> "image"        (visual look-alikes)
      text_vec  -> "description"  (matches incident descriptions)
      text_vec  -> "image"        (text-to-image)
    With more than one branch, results are fused with Reciprocal Rank Fusion.
    """
    branches = []
    if image_vec is not None:
        branches.append((image_vec, "image"))
    if text_vec is not None:
        branches.append((text_vec, "description"))
        branches.append((text_vec, "image"))
    if not branches:
        return []
    if len(branches) == 1:
        vec, using = branches[0]
        return client.query_points(
            COLLECTION, query=vec, using=using, query_filter=flt, limit=limit, with_payload=True
        ).points
    prefetch = [
        models.Prefetch(query=vec, using=using, filter=flt, limit=limit * 4) for vec, using in branches
    ]
    return client.query_points(
        COLLECTION, prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=limit, with_payload=True,
    ).points


def batch_search(client, image_vecs, flt=None, limit=3):
    """Many query images, ONE shared filter, one round-trip."""
    requests = [
        models.QueryRequest(query=v, using="image", filter=flt, limit=limit, with_payload=True)
        for v in image_vecs
    ]
    return [r.points for r in client.query_batch_points(COLLECTION, requests=requests)]


def facet_counts(client, key: str) -> dict[str, int]:
    res = client.facet(COLLECTION, key=key, limit=50)
    return {str(h.value): h.count for h in res.hits}

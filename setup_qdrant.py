"""
Step 3: Create and inspect the Qdrant defect collection.
"""

import qdrant_store as qs

from config import COLLECTION, QDRANT_URL


def main():

    print("=" * 65)
    print("VISUAL DEFECT INTELLIGENCE - QDRANT COLLECTION SETUP")
    print("=" * 65)

    print("\nConnecting to Qdrant...")
    print("Qdrant URL:", QDRANT_URL)
    print("Collection:", COLLECTION)

    # 1. Connect to Qdrant
    client = qs.get_client()

    # 2. Create collection using existing project implementation
    qs.create_collection(client, recreate=False)

    print("\nCollection creation completed.")

    # 3. Retrieve actual collection information
    info = client.get_collection(COLLECTION)

    print("\n========== COLLECTION INFORMATION ==========")

    print("Name:", COLLECTION)
    print("Status:", info.status)
    print("Points:", info.points_count)
    print("Indexed vectors:", info.indexed_vectors_count)

    # 4. Display the two named vector configurations
    print("\n========== VECTOR CONFIGURATION ==========")

    vectors = info.config.params.vectors

    if isinstance(vectors, dict):

        for name, params in vectors.items():

            print(f"\nVector name: {name}")
            print("Dimensions:", params.size)
            print("Distance:", params.distance)
            print("Datatype:", params.datatype)
            print("Memory:", params.memory)

    else:
        print(vectors)

    # 5. Display HNSW configuration
    print("\n========== HNSW CONFIGURATION ==========")

    print(info.config.hnsw_config)

    # 6. Display payload indexes
    print("\n========== PAYLOAD INDEXES ==========")

    payload_schema = info.payload_schema or {}

    if payload_schema:
        for field, schema in sorted(payload_schema.items()):
            print(field, ":", schema.data_type)
    else:
        print("No payload indexes found.")

    # 7. Count points
    result = client.count(
        collection_name=COLLECTION,
        exact=True
    )

    print("\n========== FINAL RESULT ==========")
    print("Total stored points:", result.count)

    print("\nSUCCESS: Qdrant collection inspection completed.")


if __name__ == "__main__":
    main()
"""CLI walkthrough of the four POC scenarios.   Usage: python demo.py"""
from PIL import Image

import qdrant_store as qs
from config import DATA_DIR
from embeddings import embed_images, embed_texts


def show(title, hits):
    print(f"\n=== {title}")
    for h in hits:
        p = h.payload
        print(f"  {h.score:.3f}  {p['incident_id']}  {p['defect_type']:<17} {p['status']:<8} "
              f"line={p['line_id']}  fix={p['resolution'] or '-'}")


def q_img(name):
    return embed_images([Image.open(DATA_DIR / "queries" / f"{name}.png")])[0]


def main():
    c = qs.get_client()

    show("1. Bottle caps with similar defects (image query, cap defects only)",
         qs.search(c, image_vec=q_img("cap_tilted"),
                   flt=qs.build_filter(defect_types=["cap_missing", "cap_tilted"]), limit=5))

    show("2. Seal failures (text + image, multi-vector RRF)",
         qs.search(c, image_vec=q_img("seal_failure"),
                   text_vec=embed_texts(["seal failure with liquid leaking from cap"])[0], limit=5))

    show("3. Labels with incorrect placement (image query)",
         qs.search(c, image_vec=q_img("label_misaligned"), limit=5))

    print("\n=== 4. Batch: today's defects vs previously RESOLVED incidents (shared filter)")
    names = ["cap_missing", "seal_failure", "contamination", "glass_damage"]
    flt = qs.build_filter(status="resolved")
    results = qs.batch_search(c, embed_images([Image.open(DATA_DIR / "queries" / f"{n}.png") for n in names]), flt, 1)
    for n, pts in zip(names, results):
        p = pts[0].payload
        print(f"  {n:<14} -> {p['incident_id']} ({p['defect_type']}, {pts[0].score:.3f}) "
              f"cause: {p['root_cause']} | fix: {p['resolution']}")


if __name__ == "__main__":
    main()

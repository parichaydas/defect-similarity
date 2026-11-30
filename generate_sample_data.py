"""Create synthetic amber-bottle inspection images + an incident manifest.

Replace data/images + data/manifest.json with real camera frames to go beyond the demo;
the rest of the pipeline is unchanged.
"""
import json
import random
from datetime import datetime, timedelta, timezone

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from config import DATA_DIR

W, H = 256, 384

DEFECTS = {
    "cap_missing": {
        "severity": "high",
        "descriptions": ["Bottle with missing cap, open neck exposed on conveyor",
                         "Cap not applied, bottle neck open"],
        "root_cause": "Capper chuck jam / empty cap hopper",
        "resolution": "Cleared hopper feed, recalibrated capper torque, quarantined batch",
    },
    "cap_tilted": {
        "severity": "medium",
        "descriptions": ["Cap sitting tilted on the bottle neck, not fully threaded",
                         "Misaligned cross-threaded bottle cap"],
        "root_cause": "Cap chute misalignment",
        "resolution": "Realigned cap chute, replaced worn guide rail",
    },
    "seal_failure": {
        "severity": "critical",
        "descriptions": ["Seal failure: cap gap with liquid leaking down the bottle neck",
                         "Leaking bottle, cap not sealed, liquid residue on neck and conveyor"],
        "root_cause": "Insufficient capping torque / worn liner",
        "resolution": "Torque raised to spec, liner supplier lot rejected, batch re-inspected",
    },
    "label_misaligned": {
        "severity": "low",
        "descriptions": ["Label applied crooked and shifted downward on the bottle",
                         "Incorrect label placement, skewed label"],
        "root_cause": "Labeler sensor offset",
        "resolution": "Re-zeroed labeler sensor, relabeled affected units",
    },
    "contamination": {
        "severity": "critical",
        "descriptions": ["Dark particles contaminating the liquid inside the bottle",
                         "Foreign particles floating in amber liquid"],
        "root_cause": "Filler nozzle residue",
        "resolution": "Filler line flushed and cleaned, batch quarantined and tested",
    },
    "glass_damage": {
        "severity": "high",
        "descriptions": ["Cracked glass body with visible fracture line and chipped edge",
                         "Physically damaged bottle, crack across the glass"],
        "root_cause": "Conveyor pinch point",
        "resolution": "Adjusted guide-rail gap, replaced damaged rail liner",
    },
}


def draw_bottle(defect: str, rng: random.Random):
    bg = 205 + rng.randint(-12, 12)
    img = Image.new("RGB", (W, H), (bg, bg, bg + 4))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 300, W, H], fill=(90, 90, 95))
    for x in range(0, W, 24):
        d.line([x, 300, x, H], fill=(70, 70, 75), width=2)

    jx = rng.randint(-12, 12)
    bx0, bx1, top, bot = 88 + jx, 168 + jx, 130, 310
    amber = (150 + rng.randint(-15, 15), 80 + rng.randint(-10, 10), 20)
    white = (245, 245, 245)

    d.rounded_rectangle([bx0, top + 30, bx1, bot], radius=14, fill=amber)   # body
    d.rectangle([bx0 + 22, top, bx1 - 22, top + 40], fill=amber)            # neck
    d.rectangle([bx0 + 8, top + 50, bx0 + 14, bot - 15], fill=(205, 135, 65))  # highlight

    # label
    ly, tilt = 205, 0
    if defect == "label_misaligned":
        ly += rng.randint(30, 55)
        tilt = rng.choice([-1, 1]) * rng.randint(14, 26)
    d.polygon([(bx0 + 6, ly), (bx1 - 6, ly + tilt), (bx1 - 6, ly + 58 + tilt), (bx0 + 6, ly + 58)], fill=white)
    d.text((bx0 + 12, ly + 22 + tilt // 2), "PRODUCT A", fill=(40, 40, 40))

    # cap
    if defect == "cap_missing":
        d.rectangle([bx0 + 18, top - 4, bx1 - 18, top], fill=(60, 35, 10))
    elif defect == "cap_tilted":
        ox = rng.choice([-1, 1]) * rng.randint(18, 30)
        d.polygon([(bx0 + 14 + ox, top - 40), (bx1 - 14 + ox, top - 26),
                   (bx1 - 18 + ox, top - 6), (bx0 + 18 + ox, top - 20)], fill=white)
    elif defect == "seal_failure":
        gap = rng.randint(8, 14)
        d.rectangle([bx0 + 18, top - 24 - gap, bx1 - 18, top - gap], fill=white)
        for _ in range(rng.randint(2, 3)):
            x = rng.randint(bx0 + 26, bx1 - 26)
            d.rectangle([x, top - gap, x + 4, top + rng.randint(60, 110)], fill=(185, 110, 40))
        d.ellipse([bx0 - 10, 296, bx1 + 30, 312], fill=(185, 110, 40))
    else:
        d.rectangle([bx0 + 18, top - 24, bx1 - 18, top], fill=white)

    if defect == "contamination":
        for _ in range(rng.randint(8, 16)):
            x, y, r = rng.randint(bx0 + 8, bx1 - 8), rng.randint(top + 50, bot - 10), rng.randint(2, 5)
            d.ellipse([x - r, y - r, x + r, y + r], fill=(25, 15, 10))
    if defect == "glass_damage":
        x, y = rng.randint(bx0 + 10, bx1 - 10), rng.randint(top + 50, top + 90)
        pts = [(x, y)]
        for _ in range(6):
            x += rng.randint(-14, 14)
            y += rng.randint(12, 26)
            pts.append((x, y))
        d.line(pts, fill=(245, 245, 235), width=3)
        d.polygon([(bx1 - 14, top + 60), (bx1 + 2, top + 75), (bx1 - 14, top + 92)], fill=(bg, bg, bg + 4))

    img = img.filter(ImageFilter.GaussianBlur(0.7))
    noise = np.random.default_rng(rng.randint(0, 10**6)).normal(0, 4, (H, W, 3))
    img = Image.fromarray(np.clip(np.asarray(img).astype(np.float32) + noise, 0, 255).astype(np.uint8))
    return img, [bx0 - 10, top - 45, bx1 + 30, bot + 5]


def main(per_type: int = 24):
    rng = random.Random(7)
    (DATA_DIR / "images").mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "queries").mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    manifest, n = [], 0
    for defect, meta in DEFECTS.items():
        for i in range(per_type):
            img, bbox = draw_bottle(defect, rng)
            path = f"images/{defect}_{i:03d}.png"
            img.save(DATA_DIR / path)
            resolved = rng.random() < 0.7
            n += 1
            manifest.append({
                "incident_id": f"INC-{n:04d}",
                "image_path": path,
                "bbox": bbox,
                "defect_type": defect,
                "severity": meta["severity"],
                "status": "resolved" if resolved else "open",
                "line_id": rng.choice(["L1", "L2", "L3"]),
                "product": "Product A",
                "timestamp": (now - timedelta(days=rng.randint(0, 90), hours=rng.randint(0, 23)))
                .strftime("%Y-%m-%dT%H:%M:%SZ"),
                "description": rng.choice(meta["descriptions"]),
                "root_cause": meta["root_cause"] if resolved else None,
                "resolution": meta["resolution"] if resolved else None,
            })
        q, _ = draw_bottle(defect, rng)            # fresh, un-indexed "new defect" for queries
        q.save(DATA_DIR / "queries" / f"{defect}.png")
    (DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {len(manifest)} incidents and {len(DEFECTS)} query images to {DATA_DIR}/")


if __name__ == "__main__":
    main()

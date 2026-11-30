
"""
STEP 10 - SIMULATED INDUSTRIAL CAMERA INTEGRATION

Features:
1. Simulate an industrial camera using synthetic images.
2. Capture images sequentially as camera frames.
3. Generate CLIP image embeddings.
4. Retrieve similar historical incidents from Qdrant.
5. Record camera ID and frame number.
6. Record inspection timestamps.
7. Export camera events to JSON and CSV.

Default input:
    data/camera_input/

Default output:
    reports/camera_simulation/
"""

import argparse
import csv
import json
import time

from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

import qdrant_store as qs

from config import COLLECTION
from embeddings import embed_images


SUPPORTED_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg"
}


def discover_camera_frames(input_dir: Path):
    """Discover synthetic images representing incoming camera frames."""

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Camera input directory not found: {input_dir}"
        )

    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)

    frames = sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not frames:
        raise RuntimeError(
            f"No camera frames found in {input_dir}"
        )

    return frames


def capture_frame(path: Path):
    """Simulate capturing one image from the industrial camera."""

    with Image.open(path) as source:
        image = source.convert("RGB")

    return image


def get_historical_matches(hits):
    """Convert Qdrant results to camera-event records."""

    matches = []

    for rank, hit in enumerate(hits, start=1):

        payload = hit.payload or {}

        matches.append({
            "rank": rank,
            "similarity_score": round(
                float(hit.score), 5
            ),
            "incident_id": payload.get("incident_id"),
            "defect_type": payload.get("defect_type"),
            "severity": payload.get("severity"),
            "status": payload.get("status"),
            "line_id": payload.get("line_id"),
            "root_cause": payload.get("root_cause"),
            "resolution": payload.get("resolution"),
            "historical_image_path": payload.get("image_path")
        })

    return matches


def save_json(events, summary, args, output_dir):
    """Save the complete camera simulation event log."""

    report = {
        "project": (
            "Visual Quality Inspection and Defect Intelligence"
        ),
        "step": 10,
        "simulation_type": "Synthetic Industrial Camera",
        "camera_id": args.camera_id,
        "camera_line_id": args.line_id,
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "qdrant_collection": COLLECTION,
        "configuration": {
            "capture_interval_seconds": args.interval,
            "top_k": args.top_k,
            "historical_status_filter": args.status
        },
        "summary": summary,
        "camera_events": events
    }

    path = output_dir / "camera_events.json"

    path.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    return path


def save_csv(events, output_dir):
    """Save one row per camera frame and historical match."""

    path = output_dir / "camera_events.csv"

    fields = [
        "camera_id",
        "frame_number",
        "captured_at",
        "query_image",
        "inspection_status",
        "rank",
        "similarity_score",
        "incident_id",
        "defect_type",
        "severity",
        "status",
        "line_id",
        "root_cause",
        "resolution",
        "historical_image_path"
    ]

    with path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fields
        )

        writer.writeheader()

        for event in events:

            if event["matches"]:

                for match in event["matches"]:

                    writer.writerow({
                        "camera_id": event["camera_id"],
                        "frame_number": event["frame_number"],
                        "captured_at": event["captured_at"],
                        "query_image": event["query_image"],
                        "inspection_status": (
                            event["inspection_status"]
                        ),
                        **match
                    })

            else:

                writer.writerow({
                    "camera_id": event["camera_id"],
                    "frame_number": event["frame_number"],
                    "captured_at": event["captured_at"],
                    "query_image": event["query_image"],
                    "inspection_status": "NO_MATCH"
                })

    return path


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Simulate industrial camera capture "
            "and historical defect inspection."
        )
    )

    parser.add_argument(
        "--input-dir",
        default="data/camera_input",
        help="Directory containing incoming camera frames."
    )

    parser.add_argument(
        "--output-dir",
        default="reports/camera_simulation",
        help="Directory for camera event reports."
    )

    parser.add_argument(
        "--camera-id",
        default="SIM-CAM-01",
        help="Unique simulated camera identifier."
    )

    parser.add_argument(
        "--line-id",
        default=None,
        help="Optional production line filter, e.g. L2."
    )

    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between simulated camera captures."
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of historical matches per captured frame."
    )

    parser.add_argument(
        "--status",
        choices=["any", "resolved", "open"],
        default="any",
        help="Historical incident status filter."
    )

    args = parser.parse_args()

    if args.interval < 0:
        parser.error("--interval cannot be negative.")

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    if not args.camera_id.strip():
        parser.error("--camera-id cannot be empty.")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 68)
    print("STEP 10 - INDUSTRIAL CAMERA SIMULATION")
    print("=" * 68)

    # 1. Connect to the existing Qdrant collection.
    client = qs.get_client()

    if not client.collection_exists(COLLECTION):
        raise RuntimeError(
            f"Qdrant collection not found: {COLLECTION}"
        )

    indexed_count = client.count(
        COLLECTION,
        exact=True
    ).count

    if indexed_count == 0:
        raise RuntimeError(
            "Historical Qdrant collection is empty."
        )

    print(f"Camera ID: {args.camera_id}")
    print(f"Production line: {args.line_id or 'Not specified'}")
    print(f"Qdrant collection: {COLLECTION}")
    print(f"Historical points: {indexed_count}")

    # 2. Discover incoming camera frames.
    frames = discover_camera_frames(input_dir)

    print(f"Camera input directory: {input_dir}")
    print(f"Frames discovered: {len(frames)}")
    print(f"Capture interval: {args.interval} seconds")
    print(f"Historical status filter: {args.status}")
    print(f"Top matches per frame: {args.top_k}")

    # 3. Build optional historical search filters.
    status_filter = (
        None
        if args.status == "any"
        else args.status
    )

    line_filter = (
        [args.line_id]
        if args.line_id
        else None
    )

    flt = qs.build_filter(
        status=status_filter,
        line_ids=line_filter
    )

    events = []
    skipped = []

    # 4. Simulate continuous camera frames.
    for frame_number, frame_path in enumerate(
        frames,
        start=1
    ):

        captured_at = datetime.now(
            timezone.utc
        ).isoformat()

        print("\n" + "-" * 68)

        print(
            f"CAMERA: {args.camera_id} | "
            f"FRAME: {frame_number}/{len(frames)}"
        )

        print(f"Capturing: {frame_path.name}")

        try:

            # Camera capture simulation.
            image = capture_frame(frame_path)

            print(
                f"Frame dimensions: "
                f"{image.width} x {image.height}"
            )

            # Generate the CLIP image embedding.
            image_vector = embed_images([image])[0]

            # Search historical incidents in Qdrant.
            hits = qs.search(
                client,
                image_vec=image_vector,
                flt=flt,
                limit=args.top_k
            )

            matches = get_historical_matches(hits)

            inspection_status = (
                "MATCH_FOUND"
                if matches
                else "NO_MATCH"
            )

            event = {
                "camera_id": args.camera_id,
                "camera_line_id": args.line_id,
                "frame_number": frame_number,
                "captured_at": captured_at,
                "query_image": frame_path.name,
                "frame_width": image.width,
                "frame_height": image.height,
                "inspection_status": inspection_status,
                "matches_found": len(matches),
                "matches": matches
            }

            events.append(event)

            # Display top historical match.
            if matches:

                best = matches[0]

                print(
                    f"TOP MATCH: "
                    f"{best['incident_id']} | "
                    f"{best['defect_type']} | "
                    f"score={best['similarity_score']}"
                )

                print(
                    f"Historical status: {best['status']}"
                )

            else:

                print("No historical match found.")

            print(
                f"Inspection status: {inspection_status}"
            )

        except Exception as exc:

            skipped.append({
                "frame_number": frame_number,
                "query_image": frame_path.name,
                "error": str(exc)
            })

            print(
                f"FRAME ERROR: {frame_path.name} | {exc}"
            )

        # Simulate the time between camera frames.
        if frame_number < len(frames) and args.interval > 0:
            time.sleep(args.interval)

    # 5. Generate camera event summary.
    processed = len(events)

    matched_frames = sum(
        event["inspection_status"] == "MATCH_FOUND"
        for event in events
    )

    no_match_frames = sum(
        event["inspection_status"] == "NO_MATCH"
        for event in events
    )

    total_matches = sum(
        event["matches_found"]
        for event in events
    )

    summary = {
        "frames_discovered": len(frames),
        "frames_processed": processed,
        "frames_skipped": len(skipped),
        "frames_with_matches": matched_frames,
        "frames_without_matches": no_match_frames,
        "total_historical_matches": total_matches,
        "historical_indexed_points": indexed_count
    }

    # 6. Save reports.
    json_path = save_json(
        events,
        summary,
        args,
        output_dir
    )

    csv_path = save_csv(
        events,
        output_dir
    )

    # 7. Print final result.
    print("\n" + "=" * 68)
    print("CAMERA SIMULATION SUMMARY")
    print("=" * 68)

    print(f"Camera ID:                 {args.camera_id}")
    print(f"Frames discovered:         {len(frames)}")
    print(f"Frames processed:          {processed}")
    print(f"Frames skipped:            {len(skipped)}")
    print(f"Frames with matches:       {matched_frames}")
    print(f"Frames without matches:    {no_match_frames}")
    print(f"Historical matches:        {total_matches}")

    print("\nGenerated reports:")
    print(f"JSON: {json_path}")
    print(f"CSV:  {csv_path}")

    if skipped:

        print("\nSkipped frame details:")

        for item in skipped:
            print(
                f"{item['query_image']}: {item['error']}"
            )

    print("\n" + "=" * 68)

    if processed == 0:
        raise RuntimeError(
            "Camera simulation failed: no frames processed."
        )

    if skipped:
        print(
            "COMPLETED WITH SOME SKIPPED CAMERA FRAMES"
        )
    else:
        print(
            "SUCCESS: CAMERA SIMULATION COMPLETED"
        )

    print("=" * 68)


if __name__ == "__main__":
    main()

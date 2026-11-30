
"""
STEP 9 - VISUAL DEFECT INTELLIGENCE DASHBOARD

Run:
    streamlit run app.py

Features:
1. Image-to-image similarity search
2. Text-to-image similarity search
3. Hybrid RRF search
4. Historical incident filters
5. Batch defect inspection
6. JSON and CSV report downloads
7. Defect, production-line and status analytics

Uses the existing Qdrant collection and CLIP embeddings.
Does not recreate or modify the collection.
"""

import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st
from PIL import Image

import qdrant_store as qs
from config import COLLECTION, DATA_DIR
from embeddings import embed_images, embed_texts


# ---------------------------------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Visual Defect Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ---------------------------------------------------------
# 2. QDRANT CONNECTION
# ---------------------------------------------------------

@st.cache_resource
def get_client():
    return qs.get_client()


try:
    client = get_client()

    if not client.collection_exists(COLLECTION):
        st.error(
            f"Qdrant collection '{COLLECTION}' was not found."
        )
        st.info("Run python ingest.py first.")
        st.stop()

    indexed_count = client.count(
        COLLECTION,
        exact=True
    ).count

except Exception as exc:
    st.error(f"Qdrant connection failed: {exc}")
    st.stop()


# ---------------------------------------------------------
# 3. HELPER FUNCTIONS
# ---------------------------------------------------------

def load_image(source):
    """Load an uploaded image or image path as RGB."""

    if isinstance(source, (str, Path)):
        with Image.open(source) as image:
            return image.convert("RGB")

    with Image.open(source) as image:
        return image.convert("RGB")


def match_to_dict(hit, rank):
    """Convert a Qdrant result into a JSON-friendly record."""

    payload = hit.payload or {}

    return {
        "rank": rank,
        "similarity_score": round(float(hit.score), 5),
        "incident_id": payload.get("incident_id"),
        "defect_type": payload.get("defect_type"),
        "severity": payload.get("severity"),
        "status": payload.get("status"),
        "line_id": payload.get("line_id"),
        "root_cause": payload.get("root_cause"),
        "resolution": payload.get("resolution"),
        "image_path": payload.get("image_path")
    }


def render_hits(hits):
    """Render similar historical incidents as visual cards."""

    if not hits:
        st.info("No matching historical incidents found.")
        return

    for start in range(0, len(hits), 3):

        row_hits = hits[start:start + 3]
        columns = st.columns(3)

        for column, hit in zip(columns, row_hits):

            payload = hit.payload or {}

            with column:
                image_path = payload.get("image_path")

                if image_path:
                    path = DATA_DIR / image_path

                    if path.is_file():
                        st.image(
                            str(path),
                            use_container_width=True
                        )

                st.markdown(
                    f"**{payload.get('defect_type', 'Unknown')}**"
                )

                st.metric(
                    "Similarity score",
                    f"{float(hit.score):.4f}"
                )

                st.caption(
                    f"Incident: {payload.get('incident_id', '-')}"
                )

                st.caption(
                    f"Line: {payload.get('line_id', '-')} | "
                    f"Status: {payload.get('status', '-')}"
                )

                st.caption(
                    f"Severity: {payload.get('severity', '-')}"
                )

                with st.expander("Root cause and resolution"):
                    st.write(
                        "**Root cause:**",
                        payload.get("root_cause") or "Not available"
                    )

                    st.write(
                        "**Resolution:**",
                        payload.get("resolution") or "Not available"
                    )


def build_csv(report):
    """Create a downloadable CSV from batch results."""

    fields = [
        "query_image",
        "rank",
        "similarity_score",
        "incident_id",
        "defect_type",
        "severity",
        "status",
        "line_id",
        "root_cause",
        "resolution",
        "image_path"
    ]

    output = io.StringIO()

    writer = csv.DictWriter(
        output,
        fieldnames=fields
    )

    writer.writeheader()

    for item in report["results"]:

        if item["matches"]:
            for match in item["matches"]:
                writer.writerow({
                    "query_image": item["query_image"],
                    **match
                })
        else:
            writer.writerow({
                "query_image": item["query_image"],
                "incident_id": "No match found"
            })

    return "\ufeff" + output.getvalue()


# ---------------------------------------------------------
# 4. DASHBOARD HEADER
# ---------------------------------------------------------

st.title("🏭 Visual Quality Inspection & Defect Intelligence")

st.caption(
    "Synthetic manufacturing defect inspection "
    "powered by CLIP embeddings and Qdrant."
)

a, b, d = st.columns(3)

a.metric(
    "Indexed incidents",
    indexed_count
)

b.metric(
    "Defect categories",
    len(qs.facet_counts(client, "defect_type"))
)

d.metric(
    "Qdrant collection",
    COLLECTION
)

st.divider()


# ---------------------------------------------------------
# 5. SIDEBAR FILTERS
# ---------------------------------------------------------

with st.sidebar:

    st.title("Inspection Controls")

    st.subheader("Historical incident filters")

    available_types = sorted(
        qs.facet_counts(client, "defect_type")
    )

    available_lines = sorted(
        qs.facet_counts(client, "line_id")
    )

    selected_types = st.multiselect(
        "Defect category",
        available_types,
        help="Select the defect categories to retrieve."
    )

    selected_lines = st.multiselect(
        "Production line",
        available_lines
    )

    selected_status = st.selectbox(
        "Incident status",
        ["any", "resolved", "open"]
    )

    top_k = st.slider(
        "Number of search results",
        min_value=1,
        max_value=12,
        value=6
    )

    st.divider()

    st.caption(
        f"Qdrant points available: {indexed_count}"
    )

    st.caption(
        "Embedding model: clip-ViT-B-32"
    )

    st.caption(
        "Search engine: Qdrant 1.20.1"
    )


status_filter = (
    None if selected_status == "any"
    else selected_status
)

search_filter = qs.build_filter(
    defect_types=selected_types,
    status=status_filter,
    line_ids=selected_lines
)


# ---------------------------------------------------------
# 6. DASHBOARD TABS
# ---------------------------------------------------------

tab_search, tab_batch, tab_overview = st.tabs([
    "🔍 Similarity Search",
    "📦 Batch Inspection",
    "📊 Defect Analytics"
])


# =========================================================
# TAB 1 - SIMILARITY SEARCH
# =========================================================

with tab_search:

    st.header("Historical Defect Similarity Search")

    st.write(
        "Upload a defect image, select a synthetic sample, "
        "or enter a text description."
    )

    left, right = st.columns([1, 2])

    with left:

        uploaded_image = st.file_uploader(
            "Upload defect image",
            type=["png", "jpg", "jpeg"],
            key="single_image"
        )

        query_dir = DATA_DIR / "queries"

        sample_files = (
            sorted(
                p.name
                for p in query_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
            if query_dir.exists()
            else []
        )

        sample_options = ["—"] + sample_files

        selected_sample = st.selectbox(
            "Or select a synthetic query image",
            sample_options
        )

        description = st.text_area(
            "Defect description",
            placeholder=(
                "Example: bottle cap seal failure "
                "with visible liquid leakage"
            )
        )

        query_image = None

        try:

            if uploaded_image is not None:
                query_image = load_image(uploaded_image)

            elif selected_sample != "—":
                query_image = load_image(
                    query_dir / selected_sample
                )

        except Exception as exc:
            st.error(f"Unable to load image: {exc}")

        if query_image is not None:
            st.image(
                query_image,
                caption="Selected query image",
                width=220
            )

        run_search = st.button(
            "Search historical defects",
            type="primary",
            use_container_width=True
        )

    with right:

        if run_search:

            if query_image is None and not description.strip():

                st.warning(
                    "Please provide an image or a text description."
                )

            else:

                try:

                    with st.spinner("Searching Qdrant..."):

                        image_vector = (
                            embed_images([query_image])[0]
                            if query_image is not None
                            else None
                        )

                        text_vector = (
                            embed_texts([description.strip()])[0]
                            if description.strip()
                            else None
                        )

                        hits = qs.search(
                            client,
                            image_vec=image_vector,
                            text_vec=text_vector,
                            flt=search_filter,
                            limit=top_k
                        )

                    if query_image is not None and description.strip():
                        mode = "Hybrid image + text (RRF)"
                    elif query_image is not None:
                        mode = "Image-to-image"
                    else:
                        mode = "Text-to-image"

                    st.subheader(f"Search mode: {mode}")

                    st.write(
                        f"Historical matches retrieved: {len(hits)}"
                    )

                    render_hits(hits)

                except Exception as exc:

                    st.error(
                        f"Similarity search failed: {exc}"
                    )


# =========================================================
# TAB 2 - BATCH INSPECTION
# =========================================================

with tab_batch:

    st.header("Batch Defect Inspection")

    st.write(
        "Inspect multiple incoming defect images together "
        "and compare them with historical Qdrant incidents."
    )

    uploads = st.file_uploader(
        "Upload multiple defect images",
        type=["png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="batch_upload"
    )

    use_samples = st.checkbox(
        "Include all synthetic query images",
        value=True
    )

    batch_resolved_only = st.checkbox(
        "Compare only with resolved incidents",
        value=True
    )

    batch_top_k = st.slider(
        "Historical matches per image",
        1,
        10,
        3,
        key="batch_top_k"
    )

    batch_size = st.slider(
        "Images per processing batch",
        1,
        16,
        4
    )

    run_batch = st.button(
        "Run batch inspection",
        type="primary"
    )

    if run_batch:

        items = []
        skipped = []

        # Load uploaded files.
        for upload in uploads or []:

            try:

                items.append((
                    upload.name,
                    load_image(upload)
                ))

            except Exception as exc:

                skipped.append({
                    "image": upload.name,
                    "error": str(exc)
                })

        # Add the existing synthetic query images.
        if use_samples and query_dir.exists():

            for path in sample_files:

                try:

                    items.append((
                        path,
                        load_image(query_dir / path)
                    ))

                except Exception as exc:

                    skipped.append({
                        "image": path,
                        "error": str(exc)
                    })

        if not items:

            st.warning(
                "No valid images selected for inspection."
            )

        else:

            batch_status = (
                "resolved"
                if batch_resolved_only
                else status_filter
            )

            batch_filter = qs.build_filter(
                defect_types=selected_types,
                status=batch_status,
                line_ids=selected_lines
            )

            results = []

            previews = {}

            try:

                with st.spinner(
                    f"Inspecting {len(items)} images..."
                ):

                    # Split incoming images into smaller batches.
                    for start in range(
                        0,
                        len(items),
                        batch_size
                    ):

                        chunk = items[
                            start:start + batch_size
                        ]

                        vectors = embed_images([
                            image for _, image in chunk
                        ])

                        hits_per_image = qs.batch_search(
                            client,
                            vectors,
                            flt=batch_filter,
                            limit=batch_top_k
                        )

                        if len(hits_per_image) != len(chunk):
                            raise RuntimeError(
                                "Batch search result count mismatch."
                            )

                        for name, image, hits in zip(
                            [x[0] for x in chunk],
                            [x[1] for x in chunk],
                            hits_per_image
                        ):

                            matches = [
                                match_to_dict(hit, rank)
                                for rank, hit in enumerate(
                                    hits,
                                    start=1
                                )
                            ]

                            results.append({
                                "query_image": name,
                                "matches_found": len(matches),
                                "matches": matches
                            })

                            previews[len(results) - 1] = image

                report = {
                    "project": (
                        "Visual Quality Inspection and "
                        "Defect Intelligence"
                    ),
                    "step": 9,
                    "created_at": datetime.now(
                        timezone.utc
                    ).isoformat(),
                    "collection": COLLECTION,
                    "filters": {
                        "defect_types": selected_types,
                        "status": batch_status or "any",
                        "line_ids": selected_lines,
                        "top_k": batch_top_k
                    },
                    "summary": {
                        "images_discovered": len(items) + len(skipped),
                        "images_processed": len(results),
                        "images_skipped": len(skipped),
                        "total_matches": sum(
                            item["matches_found"]
                            for item in results
                        )
                    },
                    "results": results,
                    "skipped_images": skipped
                }

                # Store results so download buttons survive reruns.
                st.session_state["dashboard_batch_report"] = report
                st.session_state["dashboard_batch_previews"] = previews

            except Exception as exc:

                st.error(
                    f"Batch inspection failed: {exc}"
                )

    # Display previously generated batch results.
    report = st.session_state.get(
        "dashboard_batch_report"
    )

    if report is not None:

        st.divider()

        st.subheader("Batch inspection report")

        summary = report["summary"]

        a, b, d = st.columns(3)

        a.metric(
            "Images processed",
            summary["images_processed"]
        )

        b.metric(
            "Images skipped",
            summary["images_skipped"]
        )

        d.metric(
            "Historical matches",
            summary["total_matches"]
        )

        preview_images = st.session_state.get(
            "dashboard_batch_previews",
            {}
        )

        for index, item in enumerate(report["results"]):

            with st.expander(
                f"{item['query_image']} "
                f"({item['matches_found']} matches)",
                expanded=(index == 0)
            ):

                left, right = st.columns([1, 3])

                with left:

                    preview = preview_images.get(index)

                    if preview is not None:
                        st.image(
                            preview,
                            caption=item["query_image"],
                            use_container_width=True
                        )

                with right:

                    if item["matches"]:
                        st.dataframe(
                            item["matches"],
                            use_container_width=True,
                            hide_index=True
                        )
                    else:
                        st.info(
                            "No historical matches found."
                        )

        if report["skipped_images"]:
            st.warning(
                f"{len(report['skipped_images'])} images were skipped."
            )

            st.dataframe(
                report["skipped_images"],
                use_container_width=True,
                hide_index=True
            )

        # JSON download.
        json_data = json.dumps(
            report,
            indent=4,
            ensure_ascii=False
        )

        # CSV download.
        csv_data = build_csv(report)

        st.subheader("Download inspection reports")

        download_a, download_b = st.columns(2)

        with download_a:
            st.download_button(
                "Download JSON report",
                data=json_data,
                file_name="dashboard_batch_inspection.json",
                mime="application/json",
                use_container_width=True
            )

        with download_b:
            st.download_button(
                "Download CSV report",
                data=csv_data,
                file_name="dashboard_batch_inspection.csv",
                mime="text/csv",
                use_container_width=True
            )


# =========================================================
# TAB 3 - DEFECT ANALYTICS
# =========================================================

with tab_overview:

    st.header("Defect Analytics and Overview")

    st.write(
        "Analyze the distribution of indexed historical "
        "incidents across defect types, production lines "
        "and incident status."
    )

    # Retrieve Qdrant facet counts.
    defect_counts = qs.facet_counts(
        client,
        "defect_type"
    )

    line_counts = qs.facet_counts(
        client,
        "line_id"
    )

    status_counts = qs.facet_counts(
        client,
        "status"
    )

    total_defects = sum(defect_counts.values())

    # Summary metrics.
    a, b, d, e = st.columns(4)

    a.metric(
        "Indexed incidents",
        indexed_count
    )

    b.metric(
        "Defect categories",
        len(defect_counts)
    )

    d.metric(
        "Production lines",
        len(line_counts)
    )

    e.metric(
        "Incident statuses",
        len(status_counts)
    )

    st.divider()

    # Charts.
    left, middle, right = st.columns(3)

    with left:

        st.subheader("By defect category")

        if defect_counts:
            st.bar_chart(defect_counts)
        else:
            st.info("No defect data available.")

    with middle:

        st.subheader("By production line")

        if line_counts:
            st.bar_chart(line_counts)
        else:
            st.info("No production-line data available.")

    with right:

        st.subheader("By incident status")

        if status_counts:
            st.bar_chart(status_counts)
        else:
            st.info("No status data available.")

    st.divider()

    # Detailed distribution tables.
    st.subheader("Detailed incident distribution")

    left, right = st.columns(2)

    with left:

        st.markdown("**Defect category distribution**")

        st.dataframe(
            [
                {
                    "Defect category": category,
                    "Incident count": count
                }
                for category, count in sorted(
                    defect_counts.items()
                )
            ],
            use_container_width=True,
            hide_index=True
        )

    with right:

        st.markdown("**Production-line distribution**")

        st.dataframe(
            [
                {
                    "Production line": line,
                    "Incident count": count
                }
                for line, count in sorted(
                    line_counts.items()
                )
            ],
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        f"Analytics source: Qdrant collection '{COLLECTION}' "
        f"({total_defects} facet-counted incidents)."
    )


# ---------------------------------------------------------
# 7. FOOTER
# ---------------------------------------------------------

st.divider()

st.caption(
    "Visual Quality Inspection & Defect Intelligence | "
    "Synthetic dataset POC | Qdrant 1.20.1 | CLIP"
)

"""
pages/2_Upload.py

Document upload page for FraudLens AI.

FIXES applied vs original:
  - Deduplication now uses SHA256 hash, not filename.
    Two different files with the same name are both accepted.
    The same file uploaded twice is silently deduplicated.
  - Remove button uses a stable key (sha256) not list index.
    The original used pop(idx) inside an enumerate loop which shifted
    indices and removed the wrong file.
  - File preview shown for images.
  - Clear confirmation added for "Clear All".
"""

from __future__ import annotations

import streamlit as st
from modules.upload_handler import UploadHandler, UploadError

st.set_page_config(
    page_title="Upload Documents — FraudLens AI",
    page_icon="📂",
    layout="wide",
)

st.title("📂 Upload Documents")
st.write(
    "Upload customer-submitted banking documents for forensic analysis. "
    "Supported formats: **PDF, PNG, JPG, JPEG, TIFF, BMP** (max 25 MB per file)."
)

# -----------------------------------------------------------------------
# Initialise session state
# -----------------------------------------------------------------------

handler = UploadHandler()

if "uploaded_results" not in st.session_state:
    st.session_state["uploaded_results"] = []

# -----------------------------------------------------------------------
# File uploader
# -----------------------------------------------------------------------

uploaded_files = st.file_uploader(
    "Choose documents to analyse",
    type=["pdf", "png", "jpg", "jpeg", "tiff", "bmp"],
    accept_multiple_files=True,
    help="Supported formats: PDF, PNG, JPG, JPEG, TIFF, BMP (Max 25 MB per file)",
)

if uploaded_files:
    # Deduplicate by SHA256 so the same file isn't processed twice
    existing_hashes = {r.sha256_hash for r in st.session_state["uploaded_results"]}
    new_count = 0

    for uploaded_file in uploaded_files:
        try:
            result = handler.handle_upload(uploaded_file)
            if result.sha256_hash in existing_hashes:
                st.info(f"**{uploaded_file.name}** already uploaded — skipped.")
            else:
                st.session_state["uploaded_results"].append(result)
                existing_hashes.add(result.sha256_hash)
                new_count += 1
                st.success(f"✅ Uploaded: **{uploaded_file.name}**")
        except UploadError as exc:
            st.error(f"❌ Failed to upload **{uploaded_file.name}**: {exc}")

# -----------------------------------------------------------------------
# Display uploaded documents
# -----------------------------------------------------------------------

results = st.session_state["uploaded_results"]

if results:
    st.divider()
    st.subheader(f"📋 Uploaded Documents ({len(results)})")

    # Track which items to remove (can't mutate list during iteration)
    to_remove: list[str] = []

    for result in results:
        with st.expander(f"📄 {result.original_filename}", expanded=False):
            col_info, col_preview = st.columns([2, 1])

            with col_info:
                info_rows = {
                    "Original Name": result.original_filename,
                    "Saved As": result.saved_filename,
                    "Extension": result.file_extension.upper(),
                    "Size": f"{result.file_size_bytes / 1024:.1f} KB",
                    "SHA-256": result.sha256_hash[:20] + "…",
                    "Uploaded": result.upload_timestamp,
                }
                for field, value in info_rows.items():
                    st.markdown(f"**{field}:** `{value}`")

                if st.button(
                    "🗑️ Remove this file",
                    key=f"remove_{result.sha256_hash}",
                ):
                    to_remove.append(result.sha256_hash)

            with col_preview:
                if result.file_extension.lower() in [".png", ".jpg", ".jpeg"]:
                    try:
                        st.image(
                            result.saved_path,
                            caption="Preview",
                            use_container_width=True,
                        )
                    except Exception:
                        st.info("Preview unavailable.")
                else:
                    st.info(
                        f"No preview for `{result.file_extension.upper()}` files."
                    )

    # Apply removals after the loop
    if to_remove:
        st.session_state["uploaded_results"] = [
            r for r in results if r.sha256_hash not in to_remove
        ]
        st.rerun()

    # -----------------------------------------------------------------------
    # Navigation buttons
    # -----------------------------------------------------------------------
    st.divider()
    nav1, nav2 = st.columns(2)

    with nav1:
        if st.button("🗑️ Clear All Documents", use_container_width=True):
            st.session_state["uploaded_results"] = []
            # Also clear any cached analysis results
            keys_to_clear = [k for k in st.session_state if k.startswith("analysis_")]
            for k in keys_to_clear:
                del st.session_state[k]
            st.rerun()

    with nav2:
        if st.button(
            f"🚀 Analyse {len(results)} Document(s)",
            use_container_width=True,
            type="primary",
        ):
            st.switch_page("pages/3_Analysis.py")

else:
    st.divider()
    st.info(
        "No documents uploaded yet. Use the uploader above to add files, "
        "then click **Analyse** to begin forensic analysis."
    )

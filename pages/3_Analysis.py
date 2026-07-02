"""
pages/3_Analysis.py  —  Phase 4

WHY THIS FILE CHANGED:
  Phases 1–3 had the entire 13-stage forensic pipeline written inline in
  this page. That made the pipeline impossible to reuse outside Streamlit
  and risked drift if the page was edited without updating training/batch
  code that needed the same logic.

  Phase 4 extracts the pipeline into modules/analysis_pipeline.py
  (AnalysisPipeline.run()). This file is now purely a UI layer:
    - Selects the document
    - Calls the pipeline once, caches the AnalysisResult in session state
    - Renders the result across the same tabs as before
    - Handles the officer decision panel (Phase 3 — unchanged behaviour)

  Functionally identical to Phase 3 from the user's perspective — same
  tabs, same fraud summary, same officer decision recording, same report
  download. The difference is purely architectural: one pipeline
  definition instead of one copy per call site.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import streamlit as st

from modules.upload_handler import UploadResult
from modules.analysis_pipeline import AnalysisPipeline, AnalysisResult
from utils.report_generator import generate_forensic_report
from database.db import initialise_db, save_officer_decision, document_already_analysed

logger = logging.getLogger(__name__)

initialise_db()

st.set_page_config(
    page_title="Analysis — FraudLens AI",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def _get_pipeline() -> AnalysisPipeline:
    """One AnalysisPipeline instance per process — all sub-modules are
    constructed once and reused across every document analysed."""
    return AnalysisPipeline()


pipeline = _get_pipeline()

# ===========================================================================
# Page header
# ===========================================================================

st.title("🔍 Document Forensic Analysis")
st.caption("AI-powered document integrity verification for banking workflows")

if not st.session_state.get("uploaded_results"):
    st.info("No documents uploaded yet. Go to **Upload** to add files.")
    if st.button("📂 Go to Upload"):
        st.switch_page("pages/2_Upload.py")
    st.stop()

uploaded_results: List[UploadResult] = st.session_state["uploaded_results"]


def _cache_key(result: UploadResult) -> str:
    return f"analysis_{result.sha256_hash}"


# ===========================================================================
# Document selector
# ===========================================================================

doc_names = [r.original_filename for r in uploaded_results]
selected_idx = st.selectbox(
    "Select document to analyse",
    range(len(doc_names)),
    format_func=lambda i: doc_names[i],
)
upload_result = uploaded_results[selected_idx]

_existing = document_already_analysed(upload_result.sha256_hash)

col_hdr, col_reanalyse = st.columns([4, 1])
with col_hdr:
    st.markdown(
        f"**File:** `{upload_result.original_filename}` &nbsp;|&nbsp; "
        f"**Size:** `{upload_result.file_size_bytes / 1024:.1f} KB` &nbsp;|&nbsp; "
        f"**Type:** `{upload_result.file_extension.upper()}`"
        + (" &nbsp;|&nbsp; ✅ *Previously analysed*" if _existing else "")
    )
with col_reanalyse:
    if st.button("🔄 Re-analyse", use_container_width=True, help="Force fresh analysis"):
        key_to_clear = _cache_key(upload_result)
        if key_to_clear in st.session_state:
            del st.session_state[key_to_clear]
        st.rerun()

# ===========================================================================
# Run pipeline (or load from session cache)
# ===========================================================================

cache_key = _cache_key(upload_result)

if cache_key not in st.session_state:
    progress = st.progress(0, text="Starting analysis…")

    def _on_progress(pct: int, label: str):
        progress.progress(pct, text=label)

    with st.spinner(""):
        st.session_state[cache_key] = pipeline.run(
            upload_result,
            progress_callback=_on_progress,
            persist_to_db=True,
        )

r: AnalysisResult = st.session_state[cache_key]
fraud = r.fraud  # guaranteed non-None by the pipeline's fail-safe

# Surface any stage failures to the bank officer transparently
if r.has_errors:
    with st.expander(f"⚠️ {len(r.errors)} analysis stage(s) reported issues", expanded=False):
        for err in r.errors:
            st.warning(f"**{err.stage}**: {err.message}")

# ===========================================================================
# Fraud Summary Banner
# ===========================================================================

st.divider()
st.subheader("🛡️ Fraud Assessment Summary")

risk_emoji = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}.get(fraud.risk_level, "⚪")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Fraud Score", f"{fraud.fraud_score:.1f} / 100")
c2.metric("Risk Level", f"{risk_emoji} {fraud.risk_level}")
c3.metric("Document Type", r.document_type)
c4.metric("Pages", r.metadata.page_count if r.metadata and r.metadata.success else "—")

st.progress(fraud.fraud_score / 100)

if fraud.risk_level == "LOW":
    st.success("✅ No strong evidence of tampering. Document appears genuine.")
elif fraud.risk_level == "MEDIUM":
    st.warning("⚠️ Suspicious indicators detected. Manual verification recommended.")
elif fraud.risk_level == "HIGH":
    st.error("🚨 High probability of manipulation. Escalate for senior review.")
elif fraud.risk_level == "CRITICAL":
    st.error("🔴 CRITICAL: Strong forgery evidence. Reject and escalate immediately.")
else:
    st.info("Risk level could not be determined — see analysis issues above.")

if r.rules and r.rules.success and r.rules.violation_count > 0:
    st.warning(
        f"📋 **{r.rules.violation_count} structural rule violation(s)** "
        f"({r.rules.high_severity_count} high severity). See **Document Rules** tab."
    )

# ===========================================================================
# Bank Officer Decision
# ===========================================================================

st.markdown("#### 🏦 Bank Officer Decision")

with st.expander("Record Decision", expanded=(fraud.risk_level in ("HIGH", "CRITICAL"))):
    off_col1, off_col2 = st.columns(2)
    short_hash = upload_result.sha256_hash[:8]
    with off_col1:
        officer_id = st.text_input(
            "Officer ID / Employee Code",
            key=f"officer_id_{short_hash}",
            placeholder="e.g. EMP-1234",
        )
    with off_col2:
        officer_notes = st.text_area(
            "Notes / Remarks",
            key=f"officer_notes_{short_hash}",
            height=80,
            placeholder="Optional remarks for the audit trail",
        )

    d1, d2, d3 = st.columns(3)
    with d1:
        if st.button("✅ Approve Document", use_container_width=True, key=f"approve_{short_hash}"):
            ok = save_officer_decision(upload_result.sha256_hash, "APPROVE",
                                        notes=officer_notes, officer_id=officer_id)
            st.success("Decision recorded: APPROVED" if ok else "Decision saved (DB pending).")
    with d2:
        if st.button("⚠️ Escalate for Review", use_container_width=True, type="primary", key=f"escalate_{short_hash}"):
            ok = save_officer_decision(upload_result.sha256_hash, "ESCALATE",
                                        notes=officer_notes, officer_id=officer_id)
            st.warning("Decision recorded: ESCALATED" if ok else "Decision saved (DB pending).")
    with d3:
        if st.button("❌ Reject Document", use_container_width=True, key=f"reject_{short_hash}"):
            ok = save_officer_decision(upload_result.sha256_hash, "REJECT",
                                        notes=officer_notes, officer_id=officer_id)
            st.error("Decision recorded: REJECTED" if ok else "Decision saved (DB pending).")

st.divider()

# ===========================================================================
# Analysis Tabs
# ===========================================================================

(
    tab_val, tab_meta, tab_ocr, tab_doctype,
    tab_fields, tab_rules,
    tab_ela, tab_font, tab_cm, tab_comp,
    tab_noise, tab_ai, tab_score,
) = st.tabs([
    "🛡️ Validation", "📊 Metadata", "📝 OCR", "📑 Document Type",
    "🗂️ Extracted Fields", "📋 Document Rules",
    "🖼️ ELA", "🔤 Font", "📋 Copy-Move", "📦 Compression",
    "🔊 Noise", "🤖 AI Prediction", "🚨 Fraud Score",
])

# ---------- Validation ----------
with tab_val:
    if r.validation:
        val = r.validation
        c1, c2 = st.columns(2)
        with c1:
            st.success("✅ File structure valid") if val.is_valid else st.error("❌ File structure invalid")
            st.metric("Validation Score", f"{val.validation_score * 100:.1f}%")
        with c2:
            st.metric("Detected Type", val.detected_file_type or "Unknown")
        for issue in val.issues:
            st.warning(f"• {issue}")
    else:
        st.error("Validation stage did not complete.")

# ---------- Metadata ----------
with tab_meta:
    meta = r.metadata
    if meta and meta.success:
        c1, c2 = st.columns(2)
        with c1:
            st.write(f"**File Type:** {meta.file_type}")
            st.write(f"**Pages:** {meta.page_count}")
            st.write(f"**Author:** {meta.author or '⚠️ Missing'}")
            st.write(f"**Creator:** {meta.creator or '⚠️ Missing'}")
        with c2:
            st.write(f"**Producer:** {meta.producer or '⚠️ Missing'}")
            st.write(f"**Title:** {meta.title or '⚠️ Missing'}")
            st.write(f"**Created:** {meta.creation_date or '⚠️ Missing'}")
            st.write(f"**Modified:** {meta.modification_date or '⚠️ Missing'}")
    else:
        st.error("Metadata extraction failed or did not run.")

# ---------- OCR ----------
with tab_ocr:
    ocr = r.ocr
    if ocr and ocr.success:
        c1, c2, c3 = st.columns(3)
        c1.metric("Confidence", f"{ocr.confidence_score:.1f}%")
        c2.metric("Word Count", ocr.word_count)
        c3.metric("Text Length", ocr.text_length)
        preview = ocr.extracted_text[:2000]
        if len(ocr.extracted_text) > 2000:
            preview += "\n\n[… truncated]"
        st.text_area("Extracted Text", value=preview, height=300, disabled=True, key=f"ocr_{selected_idx}")
    else:
        st.error("OCR failed or did not run.")
        if ocr:
            for issue in ocr.issues:
                st.write(f"• {issue}")

# ---------- Document Type ----------
with tab_doctype:
    cls = r.classifier
    if cls and cls.success:
        c1, c2, c3 = st.columns(3)
        c1.metric("Document Type", cls.document_type)
        c2.metric("Confidence", f"{cls.confidence:.1f}%")
        c3.metric("Banking Document", "✅ Yes" if cls.is_banking_document else "❓ Unknown")
        if cls.matched_keywords:
            st.write("**Matched Keywords:** " + ", ".join(f"`{k}`" for k in cls.matched_keywords))
    else:
        st.warning("Document type could not be determined.")

# ---------- Extracted Fields ----------
with tab_fields:
    if r.document_type == "AADHAAR" and r.aadhaar is not None:
        a = r.aadhaar
        st.subheader("🪪 Aadhaar Card Validation")
        c1, c2, c3 = st.columns(3)
        c1.metric("Format Valid", "✅ Yes" if a.is_valid_format else "❌ No")
        c2.metric("Verhoeff Checksum",
                  "✅ Pass" if a.is_valid_checksum else ("🔒 Masked" if a.is_masked else "❌ FAIL"))
        c3.metric("Masked Card", "Yes" if a.is_masked else "No")
        if not a.is_valid_checksum and not a.is_masked:
            st.error("⚠️ Aadhaar number fails Verhoeff check digit validation — the number may have been altered.")
        st.divider()
        for k, v in [("Aadhaar Number", a.aadhaar_number), ("Name", a.name),
                     ("Date of Birth", a.dob), ("Gender", a.gender), ("Address", a.address)]:
            st.markdown(f"**{k}:** {v or 'Not found'}")

    elif r.fields and r.fields.success and r.fields.fields:
        st.subheader(f"🗂️ Extracted Fields — {r.fields.document_type}")
        import pandas as pd
        df = pd.DataFrame(
            [(k.replace("_", " ").title(), str(v)) for k, v in r.fields.fields.items()],
            columns=["Field", "Extracted Value"],
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
        if r.fields.missing_required:
            st.error(f"**Missing required fields:** {', '.join(r.fields.missing_required)}")
    elif r.document_type == "UNKNOWN":
        st.info("Document type could not be determined — field extraction requires classification.")
    else:
        st.info(f"No fields extracted for: {r.document_type}")

# ---------- Document Rules ----------
with tab_rules:
    if r.rules and r.rules.success:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total Violations", r.rules.violation_count)
        c2.metric("High Severity", r.rules.high_severity_count)
        c3.metric("Rule Score", f"+{r.rules.total_rule_score:.1f}")

        if r.rules.violations:
            st.subheader("❌ Rule Violations")
            for v in sorted(r.rules.violations, key=lambda x: x.score_contribution, reverse=True):
                fn = {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.info}.get(v.severity, st.info)
                fn(f"**[{v.severity}]** {v.description}  (+{v.score_contribution:.0f} pts)")

        if r.rules.passed_checks:
            st.subheader("✅ Passed Checks")
            for chk in r.rules.passed_checks:
                st.success(f"• {chk}")
    elif r.document_type == "UNKNOWN":
        st.info("Document rules require a classified document type.")
    else:
        st.info(f"No rules could be run — field extraction may have failed for {r.document_type}.")

# ---------- ELA ----------
with tab_ela:
    ext = upload_result.file_extension.lower()
    if r.pdf and r.pdf.success:
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg ELA Score", f"{r.pdf.average_ela_score:.1f}")
        c2.metric("Worst-Page ELA", f"{r.pdf.worst_ela_score:.1f}")
        c3.metric("Pages Analysed", r.pdf.total_pages)
        if r.pdf.ela_images:
            cols = st.columns(min(3, len(r.pdf.ela_images)))
            for i, img in enumerate(r.pdf.ela_images):
                with cols[i % 3]:
                    st.markdown(f"**Page {i+1}**")
                    st.image(img, use_container_width=True)
    elif r.ela and r.ela.success:
        st.metric("ELA Score", f"{r.ela.ela_score:.1f} / 100")
        if r.ela.ela_score > 55:
            st.error("Strong ELA anomaly — high probability of pixel manipulation.")
        elif r.ela.ela_score > 35:
            st.warning("Moderate ELA anomaly — re-compression artefacts detected.")
        else:
            st.success("ELA within normal range.")
        if r.ela.ela_image_path and Path(r.ela.ela_image_path).exists():
            st.image(r.ela.ela_image_path, use_container_width=True)
    else:
        st.info(f"ELA supports JPG/PNG/PDF. Current: `{ext}`")

# ---------- Font ----------
with tab_font:
    if r.pdf and r.pdf.success:
        c1, c2 = st.columns(2)
        c1.metric("Avg Font Score", f"{r.pdf.average_font_score:.1f}")
        c2.metric("Worst-Page Score", f"{r.pdf.worst_font_score:.1f}")
    elif r.font and r.font.success:
        c1, c2, c3 = st.columns(3)
        c1.metric("Suspicious Regions", r.font.suspicious_count)
        c2.metric("Total Regions", r.font.total_text_regions)
        c3.metric("Avg Char Height", f"{r.font.average_font_height:.1f}px")
        for issue in r.font.issues:
            st.warning(issue)
    else:
        st.info("Font analysis supports image files and PDF.")

# ---------- Copy-Move ----------
with tab_cm:
    if r.pdf and r.pdf.success:
        c1, c2, c3 = st.columns(3)
        c1.metric("Avg Copy-Move", f"{r.pdf.average_copy_move_score:.1f}")
        c2.metric("Worst-Page", f"{r.pdf.worst_copy_move_score:.1f}")
        c3.metric("Detected Any Page", "🚨 Yes" if r.pdf.copy_move_detected_any_page else "✅ No")
    elif r.copy_move and r.copy_move.success:
        c1, c2, c3 = st.columns(3)
        c1.metric("Suspicious Regions", r.copy_move.suspicious_regions)
        c2.metric("Blocks Compared", r.copy_move.total_blocks_compared)
        c3.metric("Detected", "🚨 Yes" if r.copy_move.copy_move_detected else "✅ No")
        if r.copy_move.copy_move_detected:
            st.error(f"Copy-move tampering: {r.copy_move.suspicious_regions} duplicate block pairs.")
        else:
            st.success("No copy-move artefacts detected.")
    else:
        st.info("Copy-move detection supports image files and PDF.")

# ---------- Compression ----------
with tab_comp:
    if r.pdf and r.pdf.success:
        c1, c2 = st.columns(2)
        c1.metric("Avg Compression", f"{r.pdf.average_compression_score:.1f}")
        c2.metric("Worst-Page", f"{r.pdf.worst_compression_score:.1f}")
    elif r.compression and r.compression.success:
        st.metric("Blur/Compression Score", f"{r.compression.compression_score:.1f} / 100")
        st.metric("Laplacian Variance", f"{r.compression.raw_variance:.1f}")
        for issue in r.compression.issues:
            st.warning(issue)
    else:
        st.info("Compression analysis supports image files and PDF.")

# ---------- Noise ----------
with tab_noise:
    if r.pdf and r.pdf.success:
        c1, c2 = st.columns(2)
        c1.metric("Avg Noise", f"{r.pdf.average_noise_score:.1f}")
        c2.metric("Worst-Page", f"{r.pdf.worst_noise_score:.1f}")
    elif r.noise and r.noise.success:
        st.metric("Noise Score", f"{r.noise.noise_score:.1f} / 100")
        for issue in r.noise.issues:
            st.warning(issue)
    else:
        st.info("Noise analysis supports image files and PDF.")

# ---------- AI Prediction ----------
with tab_ai:
    pred = r.prediction
    if pred and pred.success:
        c1, c2, c3 = st.columns(3)
        c1.metric("AI Prediction", pred.prediction)
        c2.metric("Confidence", f"{pred.confidence:.1f}%")
        c3.metric("Fraud Probability", f"{pred.fraud_probability:.1f}%")
        if pipeline.predictor.is_available and pred.probabilities:
            classes = list(pipeline.predictor.encoder.classes_)
            for cls, prob in sorted(zip(classes, pred.probabilities), key=lambda x: -x[1]):
                st.write(f"• **{cls}:** {prob*100:.1f}%")
            feature_note = (
                "Model includes document rule-engine signals (Phase 4)."
                if pipeline.predictor.uses_rule_features
                else "Model uses legacy feature set — retrain with training/train_model.py "
                     "to include rule-engine signals."
            )
            st.caption(feature_note)
        else:
            st.warning(f"RF model unavailable: {pred.error if pred else 'not run'}")
    else:
        st.error(f"AI prediction failed: {pred.error if pred else 'stage did not run'}")

# ---------- Fraud Score ----------
with tab_score:
    c1, c2 = st.columns(2)
    c1.metric("Final Fraud Score", f"{fraud.fraud_score:.1f} / 100")
    c2.metric("Risk Level", f"{risk_emoji} {fraud.risk_level}")
    st.progress(fraud.fraud_score / 100)

    if fraud.reasons:
        st.subheader("Fraud Indicators")
        for reason in fraud.reasons:
            st.write(f"• {reason}")
    else:
        st.success("No fraud indicators detected.")

    if fraud.component_scores:
        st.subheader("Score Breakdown")
        import pandas as pd
        score_df = pd.DataFrame(
            [(k.replace("_", " ").title(), round(v, 1)) for k, v in fraud.component_scores.items()],
            columns=["Signal", "Points"],
        ).sort_values("Points", ascending=False)
        st.dataframe(score_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📄 Download Forensic Report")
    try:
        report_bytes = generate_forensic_report(
            upload_result=upload_result,
            fraud_result=fraud,
            classifier_result=r.classifier,
            metadata_result=r.metadata,
            ocr_result=r.ocr,
            ela_result=r.ela,
            pdf_result=r.pdf,
            fields_result=r.fields,
            rules_result=r.rules,
        )
        st.download_button(
            label="📥 Download PDF Forensic Report",
            data=report_bytes,
            file_name=f"{Path(upload_result.original_filename).stem}_fraudlens_report.pdf",
            mime="application/pdf",
            type="primary",
        )
    except Exception as exc:
        st.error(f"Report generation failed: {exc}")
        logger.error("Report error: %s", exc, exc_info=True)

    if r.db_analysis_id:
        st.caption(f"Analysis ID: {r.db_analysis_id} — recorded in audit database.")

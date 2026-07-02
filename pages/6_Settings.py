"""
pages/6_Settings.py

Application settings for FraudLens AI.

REPLACES the original placeholder (st.info("Settings page coming soon.")).
Provides configurable thresholds for fraud scoring, OCR, and analysis
stored in session state and optionally persisted to config/settings.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="Settings — FraudLens AI",
    page_icon="⚙️",
    layout="wide",
)

SETTINGS_FILE = Path("config/settings.json")

# -----------------------------------------------------------------------
# Default settings
# -----------------------------------------------------------------------

DEFAULTS = {
    "ela_high_threshold": 55.0,
    "ela_moderate_threshold": 35.0,
    "font_suspicious_ratio": 0.40,
    "font_min_count": 8,
    "copy_move_block_size": 16,
    "copy_move_min_distance": 40,
    "copy_move_suspicious_threshold": 8,
    "ocr_min_confidence": 25.0,
    "ocr_min_word_count": 10,
    "pdf_dpi": 200,
    "ela_quality": 90,
    "fraud_low_threshold": 20.0,
    "fraud_medium_threshold": 45.0,
    "fraud_high_threshold": 70.0,
    "max_file_size_mb": 25,
}


def _load_settings() -> dict:
    if SETTINGS_FILE.exists():
        try:
            with open(SETTINGS_FILE, "r") as f:
                saved = json.load(f)
            return {**DEFAULTS, **saved}
        except Exception:
            pass
    return dict(DEFAULTS)


def _save_settings(settings: dict):
    SETTINGS_FILE.parent.mkdir(exist_ok=True)
    with open(SETTINGS_FILE, "w") as f:
        json.dump(settings, f, indent=2)


# -----------------------------------------------------------------------
# Load
# -----------------------------------------------------------------------

if "settings" not in st.session_state:
    st.session_state["settings"] = _load_settings()

s = st.session_state["settings"]

# -----------------------------------------------------------------------
# UI
# -----------------------------------------------------------------------

st.title("⚙️ Settings")
st.caption("Configure analysis thresholds and system parameters")

tab_fraud, tab_forensics, tab_ocr, tab_system = st.tabs([
    "🛡️ Fraud Thresholds",
    "🔬 Forensic Parameters",
    "📝 OCR Settings",
    "🖥️ System",
])

# ------------------------------------------------------------------
# Fraud Thresholds
# ------------------------------------------------------------------
with tab_fraud:
    st.subheader("Risk Level Score Boundaries")
    st.info(
        "Documents scoring below **Low** are LOW risk. "
        "Between Low–Medium → MEDIUM. Between Medium–High → HIGH. "
        "Above High → CRITICAL."
    )

    s["fraud_low_threshold"] = st.slider(
        "LOW → MEDIUM boundary",
        min_value=5.0, max_value=40.0,
        value=float(s["fraud_low_threshold"]), step=1.0,
        help="Documents scoring above this are MEDIUM risk.",
    )
    s["fraud_medium_threshold"] = st.slider(
        "MEDIUM → HIGH boundary",
        min_value=s["fraud_low_threshold"] + 5,
        max_value=65.0,
        value=float(s["fraud_medium_threshold"]), step=1.0,
    )
    s["fraud_high_threshold"] = st.slider(
        "HIGH → CRITICAL boundary",
        min_value=s["fraud_medium_threshold"] + 5,
        max_value=95.0,
        value=float(s["fraud_high_threshold"]), step=1.0,
    )

# ------------------------------------------------------------------
# Forensic Parameters
# ------------------------------------------------------------------
with tab_forensics:
    st.subheader("ELA (Error Level Analysis)")
    s["ela_high_threshold"] = st.slider(
        "ELA — Strong Anomaly Threshold",
        min_value=20.0, max_value=90.0,
        value=float(s["ela_high_threshold"]), step=1.0,
        help="ELA scores above this are flagged as strong anomalies.",
    )
    s["ela_moderate_threshold"] = st.slider(
        "ELA — Moderate Anomaly Threshold",
        min_value=10.0, max_value=float(s["ela_high_threshold"]) - 5,
        value=float(s["ela_moderate_threshold"]), step=1.0,
    )
    s["ela_quality"] = st.slider(
        "ELA JPEG Re-save Quality",
        min_value=70, max_value=98,
        value=int(s["ela_quality"]), step=1,
        help="Lower quality = more sensitive ELA but more false positives.",
    )

    st.divider()
    st.subheader("Copy-Move Detection")
    s["copy_move_block_size"] = st.select_slider(
        "DCT Block Size (pixels)",
        options=[8, 12, 16, 24, 32],
        value=int(s["copy_move_block_size"]),
        help="Smaller blocks catch fine-grained tampering; larger blocks are faster.",
    )
    s["copy_move_min_distance"] = st.slider(
        "Minimum Spatial Separation (pixels)",
        min_value=20, max_value=150,
        value=int(s["copy_move_min_distance"]), step=5,
        help="Matched blocks must be at least this far apart to count as copy-move.",
    )
    s["copy_move_suspicious_threshold"] = st.slider(
        "Suspicious Region Count Threshold",
        min_value=2, max_value=30,
        value=int(s["copy_move_suspicious_threshold"]), step=1,
        help="Minimum number of suspicious matches to flag a document.",
    )

    st.divider()
    st.subheader("Font Analysis")
    s["font_suspicious_ratio"] = st.slider(
        "Suspicious Font Region Ratio",
        min_value=0.1, max_value=0.8,
        value=float(s["font_suspicious_ratio"]), step=0.05,
        help="Fraction of text regions that must be suspicious to flag the document.",
    )
    s["font_min_count"] = st.slider(
        "Minimum Suspicious Font Count",
        min_value=1, max_value=30,
        value=int(s["font_min_count"]), step=1,
    )

# ------------------------------------------------------------------
# OCR Settings
# ------------------------------------------------------------------
with tab_ocr:
    st.subheader("OCR Configuration")
    s["ocr_min_confidence"] = st.slider(
        "Minimum OCR Confidence for Fraud Flag (%)",
        min_value=5.0, max_value=60.0,
        value=float(s["ocr_min_confidence"]), step=1.0,
        help="Documents with OCR confidence below this are flagged as suspicious.",
    )
    s["ocr_min_word_count"] = st.slider(
        "Minimum Expected Word Count (high-stakes docs)",
        min_value=3, max_value=50,
        value=int(s["ocr_min_word_count"]), step=1,
    )
    s["pdf_dpi"] = st.select_slider(
        "PDF to Image DPI",
        options=[100, 150, 200, 250, 300],
        value=int(s["pdf_dpi"]),
        help="Higher DPI improves OCR quality but increases processing time.",
    )

# ------------------------------------------------------------------
# System
# ------------------------------------------------------------------
with tab_system:
    st.subheader("System Parameters")
    s["max_file_size_mb"] = st.slider(
        "Maximum Upload File Size (MB)",
        min_value=5, max_value=50,
        value=int(s["max_file_size_mb"]), step=5,
    )

    st.divider()
    st.subheader("System Information")
    info = {
        "FraudLens AI Version": "2.0",
        "History File": "data/history.json",
        "Models Directory": "models/",
        "Reports Directory": "reports/",
        "Temp Pages Directory": "temp_pages/",
    }
    for k, v in info.items():
        st.markdown(f"**{k}:** `{v}`")

# -----------------------------------------------------------------------
# Save / Reset
# -----------------------------------------------------------------------

st.divider()
col_save, col_reset = st.columns(2)

with col_save:
    if st.button("💾 Save Settings", type="primary", use_container_width=True):
        try:
            _save_settings(s)
            st.session_state["settings"] = s
            st.success("Settings saved successfully.")
        except Exception as exc:
            st.error(f"Failed to save settings: {exc}")

with col_reset:
    if st.button("↩️ Reset to Defaults", use_container_width=True):
        st.session_state["settings"] = dict(DEFAULTS)
        try:
            _save_settings(DEFAULTS)
        except Exception:
            pass
        st.success("Settings reset to defaults.")
        st.rerun()

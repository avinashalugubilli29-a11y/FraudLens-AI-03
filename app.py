"""
app.py  —  Phase 3

Changes vs Phase 1:
  - Reads live metrics from SQLite DB via database.db.get_stats()
    with graceful fallback to history.json if DB is empty.
  - DB initialised on startup.
  - Tesseract and OpenCV availability checks are real (not cosmetic).
  - AI model metadata shown (training date, accuracy) from
    models/model_metadata.json if present.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="FraudLens AI",
    page_icon="🛡️",
    layout="wide",
)

# Initialise DB on every startup (idempotent)
try:
    from database.db import initialise_db, get_stats, get_history
    initialise_db()
    _DB_OK = True
except Exception as _db_err:
    _DB_OK = False
    _db_err_msg = str(_db_err)


# ------------------------------------------------------------------
# Load stats
# ------------------------------------------------------------------

def _load_stats():
    if _DB_OK:
        try:
            stats = get_stats()
            if stats.get("total", 0) > 0:
                return stats
        except Exception:
            pass
    # Fallback to history.json
    hp = Path("data/history.json")
    if hp.exists():
        try:
            history = json.loads(hp.read_text())
            if isinstance(history, list) and history:
                scores = [r.get("fraud_score", 0) for r in history]
                risk_counts = {}
                for r in history:
                    lvl = r.get("risk_level", "UNKNOWN")
                    risk_counts[lvl] = risk_counts.get(lvl, 0) + 1
                return {
                    "total":    len(history),
                    "avg_score": round(sum(scores) / len(scores), 1),
                    "max_score": max(scores),
                    "low":      risk_counts.get("LOW", 0),
                    "medium":   risk_counts.get("MEDIUM", 0),
                    "high":     risk_counts.get("HIGH", 0),
                    "critical": risk_counts.get("CRITICAL", 0),
                }
        except Exception:
            pass
    return {"total": 0, "avg_score": 0, "max_score": 0,
            "low": 0, "medium": 0, "high": 0, "critical": 0}


def _load_recent():
    if _DB_OK:
        try:
            records = get_history(limit=5)
            if records:
                return records
        except Exception:
            pass
    hp = Path("data/history.json")
    if hp.exists():
        try:
            history = json.loads(hp.read_text())
            if isinstance(history, list):
                return list(reversed(history[-5:]))
        except Exception:
            pass
    return []


stats  = _load_stats()
recent = _load_recent()

# ------------------------------------------------------------------
# Header
# ------------------------------------------------------------------

st.title("🛡️ FraudLens AI")
st.caption("AI-Powered Banking Document Forensic Analysis System")
st.markdown(
    "Detect material alteration, forgery, and tampering in customer-submitted "
    "banking documents using digital forensics and machine learning."
)
st.divider()

# ------------------------------------------------------------------
# Live Metrics
# ------------------------------------------------------------------

st.subheader("📊 Analysis Overview")

c1, c2, c3, c4 = st.columns(4)
c1.metric("📄 Documents Analysed", stats.get("total", 0))
c2.metric("🚨 High + Critical",
          stats.get("high", 0) + stats.get("critical", 0))
c3.metric("✅ Low Risk Passed", stats.get("low", 0))
c4.metric("📊 Avg Fraud Score",
          f"{stats.get('avg_score', 0):.1f}" if stats.get("total", 0) else "—")

c5, c6, c7, c8 = st.columns(4)
c5.metric("🟢 LOW",      stats.get("low", 0))
c6.metric("🟡 MEDIUM",   stats.get("medium", 0))
c7.metric("🟠 HIGH",     stats.get("high", 0))
c8.metric("🔴 CRITICAL", stats.get("critical", 0))

st.divider()

# ------------------------------------------------------------------
# Quick Actions
# ------------------------------------------------------------------

st.subheader("🚀 Quick Actions")

b1, b2, b3, b4 = st.columns(4)
with b1:
    if st.button("📂 New Analysis", use_container_width=True, type="primary"):
        st.switch_page("pages/2_Upload.py")
with b2:
    if st.button("📜 View History", use_container_width=True):
        st.switch_page("pages/4_History.py")
with b3:
    if st.button("📊 Analytics", use_container_width=True):
        st.switch_page("pages/Analytics.py")
with b4:
    if st.button("📄 Reports", use_container_width=True):
        st.switch_page("pages/5_Reports.py")

st.divider()

# ------------------------------------------------------------------
# Recent Activity
# ------------------------------------------------------------------

st.subheader("📋 Recent Activity")

if recent:
    for record in recent:
        risk  = record.get("risk_level", "UNKNOWN")
        score = record.get("fraud_score", 0)
        fname = record.get("filename") or record.get("original_filename", "Unknown")
        dtype = record.get("document_type", "UNKNOWN")
        ts    = record.get("timestamp") or record.get("analysis_timestamp", "")

        emoji = {"LOW": "🟢", "MEDIUM": "🟡", "HIGH": "🟠", "CRITICAL": "🔴"}.get(risk, "⚪")
        ca, cb, cc, cd = st.columns([3, 1, 1, 2])
        ca.write(f"{emoji} **{fname}**  `{dtype}`")
        cb.write(f"Score: **{score:.1f}**")
        cc.write(f"Risk: **{risk}**")
        cd.write(f"`{ts[:19]}`")
else:
    st.info("No analysis records yet. Upload a document to get started.")

st.divider()

# ------------------------------------------------------------------
# System Status
# ------------------------------------------------------------------

st.subheader("🖥️ System Status")

s1, s2, s3, s4 = st.columns(4)

# Database
with s1:
    if _DB_OK:
        st.success("🟢 Database: Ready (SQLite)")
    else:
        st.error(f"🔴 Database: Error")

# AI Model
with s2:
    model_ok = (
        Path("models/fraud_model.pkl").exists()
        and Path("models/label_encoder.pkl").exists()
    )
    if model_ok:
        meta_path = Path("models/model_metadata.json")
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text())
                acc  = meta.get("accuracy", 0)
                st.success(f"🟢 AI Model: Ready (acc {acc:.2%})")
            except Exception:
                st.success("🟢 AI Model: Loaded")
        else:
            st.success("🟢 AI Model: Loaded")
    else:
        st.warning("🟡 AI Model: Not trained yet")

# Tesseract
with s3:
    try:
        import pytesseract
        ver = pytesseract.get_tesseract_version()
        st.success(f"🟢 Tesseract: v{ver}")
    except Exception:
        st.error("🔴 Tesseract: Not installed")

# OpenCV
with s4:
    try:
        import cv2
        st.success(f"🟢 OpenCV: v{cv2.__version__}")
    except Exception:
        st.error("🔴 OpenCV: Not installed")

st.divider()

# ------------------------------------------------------------------
# Supported Document Types
# ------------------------------------------------------------------

st.subheader("📑 Supported Banking Document Types")

doc_types = [
    ("🪪", "Aadhaar Card",       "KYC / Identity"),
    ("🗂️", "PAN Card",           "KYC / Tax"),
    ("💰", "Salary Slip",        "Income Proof"),
    ("🏦", "Bank Statement",     "Financial History"),
    ("📋", "Cheque",             "Payment Instrument"),
    ("📝", "Form 16",            "TDS Certificate"),
    ("🧾", "GST Invoice",        "Business Document"),
    ("🏠", "Rent Agreement",     "Address Proof"),
    ("🏘️", "Property Document",  "Collateral"),
    ("🚗", "Vehicle RC",         "Vehicle Loan"),
    ("💡", "Utility Bill",       "Address Proof"),
    ("📘", "Passport",           "Identity / Travel"),
    ("🚦", "Driving Licence",    "Identity / Address"),
    ("📊", "ITR",                "Income Tax Return"),
]

cols = st.columns(4)
for i, (icon, name, use_case) in enumerate(doc_types):
    with cols[i % 4]:
        st.markdown(
            f"**{icon} {name}**  \n<small style='color:grey'>{use_case}</small>",
            unsafe_allow_html=True,
        )

st.divider()
st.caption("FraudLens AI — Internal Banking Use Only | v3.0")

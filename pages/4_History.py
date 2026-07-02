"""
pages/4_History.py  —  Phase 3

Changes vs Phase 1:
  - Reads from SQLite DB via database.db.get_history() with graceful
    fallback to history.json if DB is empty or unavailable.
  - Shows officer decision column (APPROVE / ESCALATE / REJECT).
  - Shows document_type, rule_violations, ai_prediction columns.
  - Confirmation-gated clear still writes to both DB and history.json.
  - Search / filter / sort logic unchanged (no in-place mutation).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="History — FraudLens AI",
    page_icon="📜",
    layout="wide",
)

st.title("📜 Analysis History")
st.caption("Complete audit trail of all document forensic analyses")

# -----------------------------------------------------------------------
# Load data — DB first, fallback to JSON
# -----------------------------------------------------------------------

def _load_records() -> list:
    try:
        from database.db import get_history
        records = get_history(limit=1000)
        if records:
            return records
    except Exception:
        pass

    hp = Path("data/history.json")
    if hp.exists():
        try:
            data = json.loads(hp.read_text())
            return data if isinstance(data, list) else []
        except Exception:
            pass
    return []


records = _load_records()

if not records:
    st.info("No analysis records yet. Analyse a document to get started.")
    if st.button("📂 Go to Upload"):
        st.switch_page("pages/2_Upload.py")
    st.stop()

df = pd.DataFrame(records)
df["fraud_score"] = pd.to_numeric(df.get("fraud_score", 0), errors="coerce").fillna(0)

# Normalise column names (DB uses original_filename; JSON uses filename)
if "original_filename" in df.columns and "filename" not in df.columns:
    df["filename"] = df["original_filename"]
for col in ["filename", "document_type", "risk_level", "timestamp",
            "analysis_timestamp", "officer_decision", "rule_violations",
            "ai_prediction"]:
    if col not in df.columns:
        df[col] = "—"

# Unified timestamp column
df["ts"] = df["timestamp"].where(df["timestamp"] != "—", df["analysis_timestamp"])

# -----------------------------------------------------------------------
# Summary metrics
# -----------------------------------------------------------------------

risk_counts = df["risk_level"].value_counts().to_dict()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("📄 Total Analyses", len(df))
c2.metric("🟢 Low",      risk_counts.get("LOW", 0))
c3.metric("🟡 Medium",   risk_counts.get("MEDIUM", 0))
c4.metric("🟠 High",     risk_counts.get("HIGH", 0))
c5.metric("🔴 Critical", risk_counts.get("CRITICAL", 0))

st.divider()

# -----------------------------------------------------------------------
# Search & filter
# -----------------------------------------------------------------------

sf1, sf2, sf3 = st.columns([2, 1, 1])
with sf1:
    search = st.text_input("🔍 Search filename or document type")
with sf2:
    risk_filter = st.selectbox("Risk Level", ["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"])
with sf3:
    sort_order = st.selectbox("Sort by", ["Newest First", "Oldest First", "Highest Score"])

filtered = df.copy()

if search:
    sq = search.lower()
    mask = (
        filtered["filename"].str.lower().str.contains(sq, na=False)
        | filtered["document_type"].str.lower().str.contains(sq, na=False)
    )
    filtered = filtered[mask]

if risk_filter != "ALL":
    filtered = filtered[filtered["risk_level"] == risk_filter]

if sort_order == "Newest First":
    filtered = filtered.sort_values("ts", ascending=False)
elif sort_order == "Oldest First":
    filtered = filtered.sort_values("ts", ascending=True)
else:
    filtered = filtered.sort_values("fraud_score", ascending=False)

# -----------------------------------------------------------------------
# Table
# -----------------------------------------------------------------------

st.subheader(f"📋 Records ({len(filtered)} shown)")

if not filtered.empty:
    # Choose columns that are actually populated
    display_cols = ["filename", "document_type", "fraud_score", "risk_level"]

    optional = [
        ("officer_decision", "Decision"),
        ("rule_violations",  "Rule Violations"),
        ("ai_prediction",    "AI Prediction"),
        ("ts",               "Timestamp"),
    ]
    col_rename = {
        "filename":         "Filename",
        "document_type":    "Document Type",
        "fraud_score":      "Fraud Score",
        "risk_level":       "Risk Level",
    }
    for src, label in optional:
        if src in filtered.columns and filtered[src].replace("—", pd.NA).notna().any():
            display_cols.append(src)
            col_rename[src] = label

    disp = filtered[display_cols].rename(columns=col_rename)
    st.dataframe(disp, use_container_width=True, hide_index=True)

    csv = disp.to_csv(index=False)
    st.download_button(
        "📥 Download CSV",
        data=csv,
        file_name="fraudlens_history.csv",
        mime="text/csv",
    )
else:
    st.info("No records match the current filters.")

st.divider()

# -----------------------------------------------------------------------
# Clear History — confirmation required
# -----------------------------------------------------------------------

st.subheader("⚠️ Danger Zone")

if "confirm_clear" not in st.session_state:
    st.session_state["confirm_clear"] = False

if not st.session_state["confirm_clear"]:
    if st.button("🗑️ Clear All History"):
        st.session_state["confirm_clear"] = True
        st.rerun()
else:
    st.warning(
        "⚠️ This will permanently delete all analysis records from "
        "the database and history.json. This cannot be undone."
    )
    cy, cn = st.columns(2)
    with cy:
        if st.button("✅ Yes, clear everything", type="primary"):
            # Clear JSON
            hp = Path("data/history.json")
            hp.parent.mkdir(exist_ok=True)
            hp.write_text("[]")

            # Clear DB
            try:
                from database.db import clear_all_history
                clear_all_history()
            except Exception:
                pass

            st.session_state["confirm_clear"] = False
            st.success("History cleared.")
            st.rerun()
    with cn:
        if st.button("❌ Cancel"):
            st.session_state["confirm_clear"] = False
            st.rerun()

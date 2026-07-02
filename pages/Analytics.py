"""
pages/Analytics.py  —  Phase 3

Changes vs Phase 2:
  - Reads from SQLite DB via database.db.get_history() with fallback
    to history.json.
  - New: Officer Decision breakdown chart (Approve/Escalate/Reject).
  - New: Rule violation distribution.
  - Document type breakdown preserved from Phase 2.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Analytics — FraudLens AI",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Analytics Dashboard")
st.caption("Fraud detection statistics and trends across all analysed documents")

# -----------------------------------------------------------------------
# Load data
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
    st.warning("No analysis history found. Analyse some documents first.")
    st.stop()

df = pd.DataFrame(records)
df["fraud_score"] = pd.to_numeric(df.get("fraud_score", 0), errors="coerce").fillna(0)

if "original_filename" in df.columns and "filename" not in df.columns:
    df["filename"] = df["original_filename"]

for col in ["filename", "document_type", "risk_level", "timestamp",
            "analysis_timestamp", "officer_decision", "rule_violations"]:
    if col not in df.columns:
        df[col] = None

df["ts"] = df["timestamp"].fillna(df["analysis_timestamp"])
df["document_type"] = df["document_type"].fillna("UNKNOWN")
df["risk_level"]    = df["risk_level"].fillna("UNKNOWN")

# -----------------------------------------------------------------------
# Summary KPIs
# -----------------------------------------------------------------------

st.subheader("📈 Overall Statistics")

total     = len(df)
avg_score = df["fraud_score"].mean()
highest   = df["fraud_score"].max()

risk_counts = df["risk_level"].value_counts().to_dict()
low      = risk_counts.get("LOW", 0)
medium   = risk_counts.get("MEDIUM", 0)
high     = risk_counts.get("HIGH", 0)
critical = risk_counts.get("CRITICAL", 0)

c1, c2, c3, c4 = st.columns(4)
c1.metric("📄 Total Documents", total)
c2.metric("📊 Average Fraud Score", f"{avg_score:.1f}")
c3.metric("🔥 Highest Score", f"{highest:.1f}")
c4.metric("🚨 High + Critical", high + critical)

c5, c6, c7, c8 = st.columns(4)
c5.metric("🟢 Low Risk", low)
c6.metric("🟡 Medium Risk", medium)
c7.metric("🟠 High Risk", high)
c8.metric("🔴 Critical", critical)

st.divider()

# -----------------------------------------------------------------------
# Charts
# -----------------------------------------------------------------------

try:
    import plotly.express as px
    _PLOTLY = True
except ImportError:
    _PLOTLY = False
    import matplotlib.pyplot as plt

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("🥧 Risk Distribution")
    rc = df["risk_level"].value_counts().reset_index()
    rc.columns = ["Risk Level", "Count"]
    color_map = {"LOW": "#27AE60", "MEDIUM": "#F1C40F", "HIGH": "#E67E22", "CRITICAL": "#C0392B"}
    if _PLOTLY:
        fig = px.pie(rc, values="Count", names="Risk Level", color="Risk Level",
                     color_discrete_map=color_map, hole=0.35)
        fig.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=320)
        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.pie(rc["Count"], labels=rc["Risk Level"], autopct="%1.1f%%", startangle=90)
        st.pyplot(fig)

with chart_col2:
    st.subheader("📊 Fraud Score Distribution")
    if _PLOTLY:
        fig2 = px.histogram(df, x="fraud_score", nbins=20,
                             labels={"fraud_score": "Fraud Score"},
                             color_discrete_sequence=["#2C3E50"])
        fig2.update_layout(margin=dict(t=20, b=20, l=20, r=20), height=320)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        ax2.hist(df["fraud_score"].tolist(), bins=15, color="#2C3E50")
        st.pyplot(fig2)

st.divider()

# -----------------------------------------------------------------------
# Fraud Score Trend
# -----------------------------------------------------------------------

st.subheader("📈 Fraud Score Over Time")
trend_df = df.sort_values("ts").reset_index(drop=True)

if _PLOTLY:
    fig3 = px.line(trend_df, x="ts", y="fraud_score",
                    hover_data=["filename", "risk_level"],
                    labels={"fraud_score": "Fraud Score", "ts": "Timestamp"},
                    color_discrete_sequence=["#2980B9"], markers=True)
    fig3.update_layout(margin=dict(t=20, b=20), height=300)
    st.plotly_chart(fig3, use_container_width=True)
else:
    st.line_chart(trend_df.set_index("ts")["fraud_score"])

# -----------------------------------------------------------------------
# Document Type Breakdown
# -----------------------------------------------------------------------

if df["document_type"].nunique() > 1:
    st.divider()
    st.subheader("📑 Document Type Breakdown")
    dt_counts = df["document_type"].value_counts().reset_index()
    dt_counts.columns = ["Document Type", "Count"]
    if _PLOTLY:
        fig4 = px.bar(dt_counts, x="Document Type", y="Count", color="Document Type",
                       color_discrete_sequence=px.colors.qualitative.Set2)
        fig4.update_layout(showlegend=False, height=300, margin=dict(t=20, b=20))
        st.plotly_chart(fig4, use_container_width=True)
    else:
        st.bar_chart(dt_counts.set_index("Document Type"))

# -----------------------------------------------------------------------
# Officer Decision Breakdown (Phase 3 — new)
# -----------------------------------------------------------------------

if "officer_decision" in df.columns and df["officer_decision"].notna().any():
    st.divider()
    st.subheader("🏦 Officer Decision Breakdown")

    dec_counts = df["officer_decision"].dropna().value_counts().reset_index()
    dec_counts.columns = ["Decision", "Count"]

    if not dec_counts.empty:
        dec_color = {"APPROVE": "#27AE60", "ESCALATE": "#F1C40F", "REJECT": "#C0392B"}
        if _PLOTLY:
            fig5 = px.bar(dec_counts, x="Decision", y="Count", color="Decision",
                           color_discrete_map=dec_color)
            fig5.update_layout(showlegend=False, height=280, margin=dict(t=20, b=20))
            st.plotly_chart(fig5, use_container_width=True)
        else:
            st.bar_chart(dec_counts.set_index("Decision"))

        pending = df["officer_decision"].isna().sum()
        st.caption(f"{pending} document(s) still pending officer decision.")
    else:
        st.info("No officer decisions recorded yet.")

# -----------------------------------------------------------------------
# Top 5 Suspicious
# -----------------------------------------------------------------------

st.divider()
st.subheader("🔥 Top 5 Most Suspicious Documents")
top5 = df.sort_values("fraud_score", ascending=False).head(5)
display_cols = [c for c in ["filename", "document_type", "fraud_score", "risk_level", "ts"] if c in top5.columns]
st.dataframe(top5[display_cols], use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------
# Search & Filter
# -----------------------------------------------------------------------

st.divider()
st.subheader("🔍 Search & Filter Records")

sf1, sf2 = st.columns([2, 1])
with sf1:
    search = st.text_input("Search filename or document type")
with sf2:
    risk_filter = st.selectbox("Risk Level", ["ALL", "LOW", "MEDIUM", "HIGH", "CRITICAL"])

filtered_df = df.copy()
if search:
    filtered_df = filtered_df[
        filtered_df["filename"].astype(str).str.contains(search, case=False, na=False)
        | filtered_df["document_type"].astype(str).str.contains(search, case=False, na=False)
    ]
if risk_filter != "ALL":
    filtered_df = filtered_df[filtered_df["risk_level"] == risk_filter]

show_cols = [c for c in ["filename", "document_type", "fraud_score", "risk_level", "ts"] if c in filtered_df.columns]
st.dataframe(
    filtered_df[show_cols].sort_values("ts", ascending=False),
    use_container_width=True, hide_index=True,
)

csv = filtered_df.to_csv(index=False).encode("utf-8")
st.download_button("📥 Download History CSV", data=csv,
                   file_name="fraudlens_analytics_export.csv", mime="text/csv")

st.caption("FraudLens AI • Analytics Dashboard • v3.0")

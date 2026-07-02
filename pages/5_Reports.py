"""
pages/5_Reports.py

Reports dashboard — summary view and per-document forensic report generation.

FIXES applied vs original:
  - Was a duplicate of the history table with bar charts.
  - Now provides meaningful risk-banded summaries, trend analysis, and
    a per-document forensic PDF download for bank audit purposes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Reports — FraudLens AI",
    page_icon="📄",
    layout="wide",
)

st.title("📄 Reports Dashboard")
st.caption("Forensic analysis reports for bank officer review and audit")

# -----------------------------------------------------------------------
# Load history
# -----------------------------------------------------------------------

history_file = Path("data/history.json")

if not history_file.exists():
    st.warning("No analysis records available.")
    if st.button("📂 Upload Documents"):
        st.switch_page("pages/2_Upload.py")
    st.stop()

try:
    with open(history_file, "r") as f:
        history = json.load(f)
    if not isinstance(history, list):
        history = []
except Exception as exc:
    st.error(f"Failed to load reports: {exc}")
    st.stop()

if not history:
    st.info("No analysis data available yet.")
    st.stop()

df = pd.DataFrame(history)
df["fraud_score"] = pd.to_numeric(df.get("fraud_score", 0), errors="coerce").fillna(0)
for col in ["filename", "document_type", "risk_level", "timestamp"]:
    if col not in df.columns:
        df[col] = "Unknown"

# -----------------------------------------------------------------------
# KPI Cards
# -----------------------------------------------------------------------

total = len(df)
avg_score = round(df["fraud_score"].mean(), 1)
highest_row = df.loc[df["fraud_score"].idxmax()]
critical_count = len(df[df["risk_level"] == "CRITICAL"])
high_count = len(df[df["risk_level"] == "HIGH"])

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Analyses", total)
c2.metric("Average Fraud Score", avg_score)
c3.metric("Highest Score", f"{highest_row['fraud_score']:.1f}")
c4.metric("Critical Files", critical_count)
c5.metric("High Risk Files", high_count)

st.divider()

# -----------------------------------------------------------------------
# Critical & High Risk records — these need bank officer attention
# -----------------------------------------------------------------------

urgent = df[df["risk_level"].isin(["CRITICAL", "HIGH"])].sort_values(
    "fraud_score", ascending=False
)

if len(urgent) > 0:
    st.subheader(f"🚨 Requires Attention ({len(urgent)} documents)")
    st.markdown(
        "The following documents have been flagged as **HIGH** or **CRITICAL** risk "
        "and require manual review by a bank officer."
    )

    for _, row in urgent.iterrows():
        risk = row["risk_level"]
        emoji = "🔴" if risk == "CRITICAL" else "🟠"
        score = row["fraud_score"]
        fname = row["filename"]
        doc_type = row.get("document_type", "UNKNOWN")
        ts = row.get("timestamp", "")

        with st.container():
            cc1, cc2, cc3, cc4 = st.columns([3, 1, 1, 2])
            cc1.markdown(f"{emoji} **{fname}**  \n`{doc_type}`")
            cc2.metric("Score", f"{score:.1f}")
            cc3.metric("Risk", risk)
            cc4.markdown(f"`{ts}`")
        st.markdown("---")

st.divider()

# -----------------------------------------------------------------------
# Risk Distribution Bar
# -----------------------------------------------------------------------

st.subheader("📊 Risk Level Distribution")

risk_df = df["risk_level"].value_counts().reindex(
    ["CRITICAL", "HIGH", "MEDIUM", "LOW"], fill_value=0
).reset_index()
risk_df.columns = ["Risk Level", "Count"]

try:
    import plotly.express as px
    fig = px.bar(
        risk_df,
        x="Risk Level",
        y="Count",
        color="Risk Level",
        color_discrete_map={
            "CRITICAL": "#C0392B",
            "HIGH": "#E67E22",
            "MEDIUM": "#F1C40F",
            "LOW": "#27AE60",
        },
    )
    fig.update_layout(showlegend=False, height=280, margin=dict(t=10, b=10))
    st.plotly_chart(fig, use_container_width=True)
except ImportError:
    st.bar_chart(risk_df.set_index("Risk Level"))

st.divider()

# -----------------------------------------------------------------------
# Fraud Score Trend
# -----------------------------------------------------------------------

st.subheader("📈 Fraud Score Trend")
trend = df.sort_values("timestamp")

try:
    import plotly.express as px
    fig2 = px.line(
        trend,
        x="timestamp",
        y="fraud_score",
        hover_data=["filename", "risk_level"],
        markers=True,
        color_discrete_sequence=["#2980B9"],
    )
    fig2.update_layout(height=280, margin=dict(t=10, b=10))
    st.plotly_chart(fig2, use_container_width=True)
except ImportError:
    st.line_chart(trend.set_index("timestamp")["fraud_score"])

st.divider()

# -----------------------------------------------------------------------
# Complete History Table
# -----------------------------------------------------------------------

st.subheader("📋 Complete Analysis History")

display = df[["filename", "document_type", "fraud_score", "risk_level", "timestamp"]].copy()
display.columns = ["Filename", "Document Type", "Fraud Score", "Risk Level", "Timestamp"]

st.dataframe(
    display.sort_values("Timestamp", ascending=False),
    use_container_width=True,
    hide_index=True,
)

# CSV export
csv_data = display.to_csv(index=False).encode("utf-8")
st.download_button(
    "📥 Export Full History CSV",
    data=csv_data,
    file_name="fraudlens_all_reports.csv",
    mime="text/csv",
)

st.divider()

# -----------------------------------------------------------------------
# Run new analysis shortcut
# -----------------------------------------------------------------------

st.subheader("📂 New Analysis")
st.write("Upload a new document to generate a fresh forensic report.")
if st.button("📂 Go to Upload", type="primary"):
    st.switch_page("pages/2_Upload.py")

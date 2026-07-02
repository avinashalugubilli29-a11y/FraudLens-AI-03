"""
pages/7_About.py  —  Phase 3

Production "About" page for hackathon judges and bank stakeholders.
Documents system architecture, supported document types, and the
forensic methodology in a presentable format.
"""

from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

st.set_page_config(
    page_title="About — FraudLens AI",
    page_icon="ℹ️",
    layout="wide",
)

st.title("ℹ️ About FraudLens AI")
st.caption("Offline AI-Powered Banking Document Forensic Analysis System")

st.divider()

# -----------------------------------------------------------------------
# Overview
# -----------------------------------------------------------------------

st.subheader("🎯 Problem Statement")
st.markdown(
    """
Banks receive printed customer documents (loan applications, KYC forms,
salary slips, bank statements, identity documents) for manual scrutiny
by branch officers. The major risk in this process is **material
alteration** — changed salary figures, edited bank statements, tampered
identity numbers, substituted photographs, and forged signatures.

FraudLens AI assists bank officers in identifying suspicious documents
during manual verification by combining **digital image forensics**,
**OCR-based field extraction**, **deterministic rule validation**, and
**machine learning** into a single offline analysis pipeline.
"""
)

st.divider()

# -----------------------------------------------------------------------
# Architecture
# -----------------------------------------------------------------------

st.subheader("🏗️ System Architecture")

arch_col1, arch_col2 = st.columns(2)

with arch_col1:
    st.markdown(
        """
**Pipeline Stages:**

1. **Upload & Validation** — SHA-256 fingerprinting, magic-byte
   content verification (rejects disguised file types)
2. **Metadata Extraction** — PDF/image internal properties
3. **OCR** — Tesseract with preprocessing (denoise, adaptive
   threshold, deskew) at 200 DPI for PDFs
4. **Document Classification** — keyword-frequency matching across
   14 Indian banking document types
5. **Field Extraction** — structured regex extraction per document type
6. **Rule Validation** — deterministic arithmetic & format checks
   (IFSC, PAN, GSTIN, Aadhaar Verhoeff, salary arithmetic)
7. **Image Forensics** — ELA, copy-move (DCT-based), font
   consistency, noise, compression analysis
8. **Fraud Scoring** — weighted additive model combining all signals
9. **AI Prediction** — Random Forest classifier (DocTamper-trained)
10. **Reporting** — forensic PDF with full audit trail
"""
    )

with arch_col2:
    st.markdown(
        """
**Forensic Signals Used:**

- 🖼️ **ELA** (Error Level Analysis) — detects re-compression
  artefacts from pixel-level editing
- 📋 **Copy-Move Detection** — DCT block matching identifies
  duplicated regions (cloned signatures, copied stamps)
- 🔤 **Font Consistency** — flags character height outliers
  suggesting pasted text
- 📊 **Metadata Forensics** — detects editing software signatures,
  missing creation metadata
- 📝 **OCR Confidence** — flags documents with unreadable or
  obscured text regions
- 🔢 **Arithmetic Validation** — gross − deductions = net,
  taxable + tax = total, etc.
- 🪪 **Format Validation** — IFSC, PAN, GSTIN, Aadhaar (Verhoeff
  checksum), vehicle registration patterns
"""
    )

st.divider()

# -----------------------------------------------------------------------
# Supported Documents
# -----------------------------------------------------------------------

st.subheader("📑 Supported Banking Document Types")

doc_types = [
    ("AADHAAR",           "Identity / KYC", "Verhoeff checksum, format validation"),
    ("PAN",                "Identity / Tax", "Format validation (AAAAA9999A)"),
    ("SALARY_SLIP",        "Income Proof",   "Gross − deductions = net arithmetic check"),
    ("BANK_STATEMENT",     "Financial History", "IFSC format, balance consistency"),
    ("CHEQUE",              "Payment Instrument", "MICR/IFSC format, amount validation"),
    ("FORM16",              "Tax Certificate", "TDS ≤ gross salary check"),
    ("GST",                  "Business Document", "GSTIN format, tax arithmetic"),
    ("RENT_AGREEMENT",      "Address Proof",  "Deposit-to-rent ratio plausibility"),
    ("PROPERTY_DOCUMENT",   "Collateral",     "Stamp duty ratio validation"),
    ("VEHICLE_RC",          "Vehicle Loan",   "Registration format, chassis number length"),
    ("UTILITY_BILL",        "Address Proof",  "Consumer number, amount validation"),
    ("PASSPORT",            "Identity",       "Passport number format, expiry presence"),
    ("DRIVING_LICENSE",     "Identity",       "Licence number, validity date"),
    ("ITR",                  "Income Tax Return", "Gross − deductions = taxable income"),
]

import pandas as pd
df = pd.DataFrame(doc_types, columns=["Document Type", "Banking Use Case", "Key Validation"])
st.dataframe(df, use_container_width=True, hide_index=True)

st.divider()

# -----------------------------------------------------------------------
# Model Information
# -----------------------------------------------------------------------

st.subheader("🤖 AI Model")

meta_path = Path("models/model_metadata.json")
if meta_path.exists():
    try:
        meta = json.loads(meta_path.read_text())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy", f"{meta.get('accuracy', 0):.2%}")
        c2.metric("Training Samples", meta.get("training_samples", "—"))
        c3.metric("Trees", meta.get("n_estimators", "—"))
        c4.metric("Trained", meta.get("trained_at", "—")[:10])

        st.markdown("**Features used:**")
        st.write(", ".join(f"`{f}`" for f in meta.get("features", [])))

        if meta.get("feature_importances"):
            st.markdown("**Feature Importance:**")
            imp_df = pd.DataFrame(
                meta["feature_importances"].items(),
                columns=["Feature", "Importance"],
            ).sort_values("Importance", ascending=False)
            st.bar_chart(imp_df.set_index("Feature"))
    except Exception as exc:
        st.warning(f"Could not load model metadata: {exc}")
else:
    st.info(
        "Model metadata not found. Train the model by running "
        "`training/train_model.py` after generating `training/features.csv`."
    )

st.divider()

# -----------------------------------------------------------------------
# Limitations & Disclaimer
# -----------------------------------------------------------------------

st.subheader("⚠️ Known Limitations")
st.markdown(
    """
- **Digitally-edited PDFs** (text changed in a PDF editor rather than
  rasterised) are harder to detect via pixel-level forensics — the
  system relies more heavily on metadata and arithmetic checks for these.
- **High-quality professional forgeries** that match surrounding JPEG
  compression may produce low ELA scores.
- **OCR accuracy** depends on document photo quality; very poor
  lighting or extreme skew can reduce field extraction reliability.
- This system is a **decision-support tool**, not a final authority.
  All flagged documents require human officer review before any
  approval, rejection, or escalation decision.
"""
)

st.divider()
st.caption(
    "FraudLens AI — Built for banking document forensic analysis. "
    "For internal banking use only."
)

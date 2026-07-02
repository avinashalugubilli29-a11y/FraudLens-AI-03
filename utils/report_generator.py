"""
utils/report_generator.py  — Phase 2 update

Adds to Phase 1:
  - Extracted structured fields table in report
  - Document rules violations section with severity colour-coding
  - Aadhaar Verhoeff validation result shown when applicable
"""

from __future__ import annotations

import io
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

logger = logging.getLogger(__name__)

_RED    = colors.HexColor("#C0392B")
_ORANGE = colors.HexColor("#E67E22")
_YELLOW = colors.HexColor("#F1C40F")
_GREEN  = colors.HexColor("#27AE60")
_DARK   = colors.HexColor("#2C3E50")
_LIGHT  = colors.HexColor("#F2F2F2")
_GREY   = colors.HexColor("#BDC3C7")
_WHITE  = colors.white

_RISK_COLORS = {"LOW": _GREEN, "MEDIUM": _YELLOW, "HIGH": _ORANGE, "CRITICAL": _RED}

_RISK_RECOMMENDATIONS = {
    "LOW": (
        "Document appears genuine. Proceed with standard verification workflow."
    ),
    "MEDIUM": (
        "Suspicious indicators detected. Manual cross-verification of fields "
        "is recommended before approval."
    ),
    "HIGH": (
        "High probability of manipulation. Escalate to senior officer. "
        "Do not approve without additional verification."
    ),
    "CRITICAL": (
        "Strong forensic evidence of forgery. Reject document and escalate "
        "to fraud investigation team immediately."
    ),
}

_SEV_COLORS = {"HIGH": _RED, "MEDIUM": _ORANGE, "LOW": _YELLOW}


def generate_forensic_report(
    upload_result,
    fraud_result,
    classifier_result=None,
    metadata_result=None,
    ocr_result=None,
    ela_result=None,
    pdf_result=None,
    fields_result=None,     # Phase 2
    rules_result=None,      # Phase 2
) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=A4,
        rightMargin=20*mm, leftMargin=20*mm,
        topMargin=20*mm, bottomMargin=20*mm,
    )
    styles = getSampleStyleSheet()
    story = []

    title_s = ParagraphStyle("T", parent=styles["Title"], fontSize=18,
                              textColor=_DARK, spaceAfter=4, alignment=TA_CENTER)
    sub_s   = ParagraphStyle("S", parent=styles["Normal"], fontSize=10,
                              textColor=colors.grey, alignment=TA_CENTER, spaceAfter=12)
    sec_s   = ParagraphStyle("H", parent=styles["Heading2"], fontSize=11,
                              textColor=_DARK, spaceBefore=10, spaceAfter=4)
    body_s  = ParagraphStyle("B", parent=styles["Normal"], fontSize=9, leading=14)
    verdict_s = ParagraphStyle("V", parent=styles["Normal"], fontSize=14,
                                textColor=_WHITE, alignment=TA_CENTER, spaceAfter=4)
    small_s = ParagraphStyle("Sm", parent=styles["Normal"], fontSize=7,
                              textColor=colors.grey, alignment=TA_CENTER)

    # ---- Header ----
    story += [
        Paragraph("FraudLens AI", title_s),
        Paragraph("Banking Document Forensic Analysis Report", sub_s),
        HRFlowable(width="100%", thickness=1, color=_DARK),
        Spacer(1, 5*mm),
    ]

    # ---- 1. Document ID ----
    story.append(Paragraph("1. Document Identification", sec_s))
    doc_type = (
        classifier_result.document_type
        if classifier_result and classifier_result.success else "UNKNOWN"
    )
    id_rows = [
        ["Field", "Value"],
        ["Original Filename", upload_result.original_filename],
        ["Document Type",     doc_type],
        ["File Extension",    upload_result.file_extension.upper()],
        ["File Size",         f"{upload_result.file_size_bytes/1024:.1f} KB"],
        ["SHA-256 (partial)", upload_result.sha256_hash[:32] + "…"],
        ["Analysis Timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S UTC")],
        ["Upload Timestamp",  upload_result.upload_timestamp],
    ]
    if metadata_result and metadata_result.success:
        id_rows += [
            ["Page Count",    str(metadata_result.page_count)],
            ["Creator",       metadata_result.creator or "Not present"],
            ["Producer",      metadata_result.producer or "Not present"],
            ["Creation Date", metadata_result.creation_date or "Not present"],
            ["Modified Date", metadata_result.modification_date or "Not present"],
        ]
    story.append(_table(id_rows))
    story.append(Spacer(1, 5*mm))

    # ---- 2. Risk Verdict ----
    story.append(Paragraph("2. Risk Assessment Verdict", sec_s))
    rc = _RISK_COLORS.get(fraud_result.risk_level, _DARK)
    vt = Table(
        [[Paragraph(
            f"{fraud_result.risk_level} RISK  —  Score: {fraud_result.fraud_score:.1f} / 100",
            verdict_s,
        )]],
        colWidths=["100%"],
    )
    vt.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,-1), rc),
        ("TOPPADDING",    (0,0),(-1,-1), 10),
        ("BOTTOMPADDING", (0,0),(-1,-1), 10),
    ]))
    story.append(vt)
    story.append(Spacer(1, 3*mm))
    rec = _RISK_RECOMMENDATIONS.get(fraud_result.risk_level, "")
    story.append(Paragraph(f"<b>Recommendation:</b> {rec}", body_s))
    story.append(Spacer(1, 5*mm))

    # ---- 3. Fraud Indicators ----
    story.append(Paragraph("3. Fraud Indicators Detected", sec_s))
    if fraud_result.reasons:
        rows = [["#", "Indicator"]]
        for i, r in enumerate(fraud_result.reasons, 1):
            rows.append([str(i), r])
        story.append(_table(rows, col_widths=[10*mm, None]))
    else:
        story.append(Paragraph("No fraud indicators detected.", body_s))
    story.append(Spacer(1, 5*mm))

    # ---- 4. Score Breakdown ----
    if fraud_result.component_scores:
        story.append(Paragraph("4. Score Breakdown by Signal", sec_s))
        rows = [["Signal", "Points"]]
        for sig, pts in sorted(fraud_result.component_scores.items(), key=lambda x: -x[1]):
            rows.append([sig.replace("_", " ").title(), f"{pts:.1f}"])
        rows.append(["TOTAL (capped at 100)", f"{fraud_result.fraud_score:.1f}"])
        story.append(_table(rows))
        story.append(Spacer(1, 5*mm))

    # ---- 5. Extracted Fields (Phase 2) ----
    if fields_result and fields_result.success and fields_result.fields:
        story.append(Paragraph("5. Extracted Document Fields", sec_s))
        rows = [["Field", "Extracted Value"]]
        for k, v in fields_result.fields.items():
            rows.append([k.replace("_", " ").title(), str(v)])
        story.append(_table(rows))
        if fields_result.missing_required:
            story.append(Spacer(1, 2*mm))
            story.append(Paragraph(
                f"<b>Missing required fields:</b> {', '.join(fields_result.missing_required)}",
                body_s,
            ))
        story.append(Spacer(1, 5*mm))

    # ---- 6. Document Rule Violations (Phase 2) ----
    if rules_result and rules_result.success:
        story.append(Paragraph("6. Document Rule Validation", sec_s))
        summary_rows = [
            ["Total Violations", str(rules_result.violation_count)],
            ["High Severity",    str(rules_result.high_severity_count)],
            ["Rule Score Contribution", f"+{rules_result.total_rule_score:.1f} pts"],
        ]
        story.append(_table([["Metric", "Value"]] + summary_rows))
        story.append(Spacer(1, 3*mm))

        if rules_result.violations:
            story.append(Paragraph("Violations:", body_s))
            for v in sorted(rules_result.violations, key=lambda x: x.score_contribution, reverse=True):
                sev_c = _SEV_COLORS.get(v.severity, _DARK)
                vt2 = Table(
                    [[Paragraph(f"[{v.severity}] {v.description} (+{v.score_contribution:.0f} pts)", body_s)]],
                    colWidths=["100%"],
                )
                vt2.setStyle(TableStyle([
                    ("LEFTBORDERPADDING", (0,0),(-1,-1), 6),
                    ("BACKGROUND", (0,0),(-1,-1), colors.HexColor("#FFF9F9") if v.severity == "HIGH" else _LIGHT),
                    ("LEFTPADDING",  (0,0),(-1,-1), 8),
                    ("TOPPADDING",   (0,0),(-1,-1), 4),
                    ("BOTTOMPADDING",(0,0),(-1,-1), 4),
                    ("BOX", (0,0),(-1,-1), 1, sev_c),
                ]))
                story.append(vt2)
                story.append(Spacer(1, 1*mm))

        if rules_result.passed_checks:
            story.append(Spacer(1, 2*mm))
            story.append(Paragraph("Passed Checks:", body_s))
            for chk in rules_result.passed_checks:
                story.append(Paragraph(f"✓ {chk}", body_s))
        story.append(Spacer(1, 5*mm))

    # ---- 7. OCR Excerpt ----
    section_num = 7
    if ocr_result and ocr_result.success:
        story.append(Paragraph(f"{section_num}. OCR Text Extract (first 500 characters)", sec_s))
        section_num += 1
        excerpt = (ocr_result.extracted_text or "")[:500].replace("\n", " ").strip() or "[No text]"
        story.append(Paragraph(
            f"<i>Confidence: {ocr_result.confidence_score:.1f}% | Words: {ocr_result.word_count}</i>",
            body_s,
        ))
        ot = Table([[Paragraph(excerpt, body_s)]], colWidths=["100%"])
        ot.setStyle(TableStyle([
            ("BACKGROUND",   (0,0),(-1,-1), _LIGHT),
            ("TOPPADDING",   (0,0),(-1,-1), 6),
            ("BOTTOMPADDING",(0,0),(-1,-1), 6),
            ("LEFTPADDING",  (0,0),(-1,-1), 8),
            ("RIGHTPADDING", (0,0),(-1,-1), 8),
        ]))
        story.append(ot)
        story.append(Spacer(1, 5*mm))

    # ---- 8. ELA Heatmap ----
    ela_path: Optional[str] = None
    if ela_result and ela_result.success and ela_result.ela_image_path:
        ela_path = ela_result.ela_image_path
    elif pdf_result and pdf_result.success and pdf_result.ela_images:
        ela_path = pdf_result.ela_images[0]

    if ela_path and Path(ela_path).exists():
        story.append(Paragraph(f"{section_num}. ELA Heatmap", sec_s))
        section_num += 1
        score_label = (
            f"ELA Score: {ela_result.ela_score:.1f}/100"
            if ela_result else
            f"Worst-page ELA: {pdf_result.worst_ela_score:.1f}/100"
        )
        story.append(Paragraph(score_label + " — Bright regions indicate possible manipulation.", body_s))
        story.append(Spacer(1, 2*mm))
        try:
            story.append(RLImage(ela_path, width=120*mm, height=80*mm))
        except Exception:
            story.append(Paragraph("[ELA image unavailable]", body_s))
        story.append(Spacer(1, 5*mm))

    # ---- Sign-off ----
    story.append(PageBreak())
    story.append(Paragraph(f"{section_num}. Bank Officer Sign-off", sec_s))
    story.append(Spacer(1, 4*mm))
    sig_rows = [
        ["Field", "Details"],
        ["Analysing Officer Name", " " * 60],
        ["Employee ID / Branch Code", " " * 60],
        ["Date of Review", " " * 60],
        ["Decision", "☐  Approve     ☐  Escalate     ☐  Reject"],
        ["Notes / Remarks", " " * 60],
        ["Supervisor Sign-off", " " * 60],
    ]
    story.append(_table(sig_rows, col_widths=[55*mm, None]))
    story.append(Spacer(1, 5*mm))
    story.append(HRFlowable(width="100%", thickness=0.5, color=_GREY))
    story.append(Spacer(1, 2*mm))
    story.append(Paragraph(
        "Generated by FraudLens AI — For internal banking use only. "
        "This report is a forensic analysis aid and does not constitute a "
        "final determination of document authenticity.",
        small_s,
    ))

    doc.build(story)
    return buffer.getvalue()


def _table(data: list, col_widths=None) -> Table:
    page_w = A4[0] - 40*mm
    if col_widths is None:
        col_widths = [50*mm, page_w - 50*mm]
    else:
        fixed = sum(w for w in col_widths if w is not None)
        nc = col_widths.count(None)
        fill = (page_w - fixed) / nc if nc else 0
        col_widths = [w if w is not None else fill for w in col_widths]

    ss = getSampleStyleSheet()
    hdr = ParagraphStyle("TH", parent=ss["Normal"], fontSize=8, fontName="Helvetica-Bold", leading=11)
    bdy = ParagraphStyle("TB", parent=ss["Normal"], fontSize=8, leading=11)

    td = []
    for i, row in enumerate(data):
        s = hdr if i == 0 else bdy
        td.append([Paragraph(str(c), s) for c in row])

    t = Table(td, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND",    (0,0),(-1,0), _DARK),
        ("TEXTCOLOR",     (0,0),(-1,0), _WHITE),
        ("ROWBACKGROUNDS",(0,1),(-1,-1), [_WHITE, _LIGHT]),
        ("GRID",          (0,0),(-1,-1), 0.4, _GREY),
        ("TOPPADDING",    (0,0),(-1,-1), 4),
        ("BOTTOMPADDING", (0,0),(-1,-1), 4),
        ("LEFTPADDING",   (0,0),(-1,-1), 6),
        ("RIGHTPADDING",  (0,0),(-1,-1), 6),
        ("VALIGN",        (0,0),(-1,-1), "TOP"),
    ]))
    return t

"""
modules/document_classifier.py

Classifies banking documents by type using keyword matching on OCR output.

FIXES applied vs original:
  - Now loads keyword database from config/document_keywords.json instead
    of hardcoding. Falls back to built-in defaults if config missing.
  - CHEQUE keywords tightened — original used "pay","rupees","bearer" which
    match almost any financial document. Now requires MICR/cheque-specific terms.
  - Tiebreaker added: when two document types match the same keyword count,
    prefer the one with higher keyword density (matched/total keywords ratio).
  - Confidence formula now uses ratio of matched keywords to total keywords
    for that type, not absolute count — so types with many keywords aren't
    unfairly penalized.
  - Returns matched_keywords sorted for consistent display.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from modules.ocr import OCRResult

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "document_keywords.json"

# -----------------------------------------------------------------------
# Default keyword database (used when config/document_keywords.json absent)
# -----------------------------------------------------------------------
_DEFAULT_KEYWORDS: Dict[str, List[str]] = {
    "AADHAAR": [
        "government of india",
        "aadhaar",
        "uidai",
        "unique identification",
        "year of birth",
        "dob",
        "enrolment",
    ],
    "PAN": [
        "income tax department",
        "permanent account number",
        "pan",
        "income tax",
        "govt of india",
    ],
    "SALARY_SLIP": [
        "salary slip",
        "pay slip",
        "payslip",
        "gross salary",
        "net salary",
        "net pay",
        "employee id",
        "employee code",
        "earnings",
        "deductions",
        "basic pay",
        "hra",
        "provident fund",
        "pf",
        "tds",
    ],
    "BANK_STATEMENT": [
        "account statement",
        "statement of account",
        "statement period",
        "transaction",
        "transactions",
        "opening balance",
        "closing balance",
        "available balance",
        "debit",
        "credit",
        "ifsc",
        "branch",
    ],
    "CHEQUE": [
        "cheque",
        "micr",
        "account payee only",
        "not negotiable",
        "pay to the order of",
        "drawn on",
        "crossing",
    ],
    "FORM16": [
        "form no.16",
        "form 16",
        "tds certificate",
        "tax deducted at source",
        "income under the head salaries",
        "assessment year",
        "pan of deductor",
    ],
    "GST": [
        "gstin",
        "gstr",
        "tax invoice",
        "goods and services tax",
        "place of supply",
        "hsn",
        "sgst",
        "cgst",
        "igst",
    ],
    "RENT_AGREEMENT": [
        "lease agreement",
        "rent agreement",
        "rental agreement",
        "lessor",
        "lessee",
        "monthly rent",
        "security deposit",
        "tenancy",
    ],
    "PROPERTY_DOCUMENT": [
        "sale deed",
        "property",
        "sub-registrar",
        "stamp duty",
        "market value",
        "survey number",
        "khata",
        "encumbrance",
    ],
    "VEHICLE_RC": [
        "registration certificate",
        "vehicle registration",
        "rc book",
        "chassis number",
        "engine number",
        "rto",
        "regional transport",
        "fuel type",
    ],
    "UTILITY_BILL": [
        "electricity bill",
        "water bill",
        "gas bill",
        "consumer number",
        "meter reading",
        "units consumed",
        "due date",
        "electricity supply",
        "municipal",
    ],
    "PASSPORT": [
        "passport",
        "republic of india",
        "date of issue",
        "date of expiry",
        "place of birth",
        "nationality",
        "type of passport",
    ],
    "DRIVING_LICENSE": [
        "driving licence",
        "driving license",
        "dl number",
        "licence number",
        "transport authority",
        "valid till",
        "class of vehicle",
    ],
    "ITR": [
        "income tax return",
        "itr",
        "assessment year",
        "total income",
        "tax payable",
        "refund",
        "acknowledgement number",
        "filed on",
    ],
}


@dataclass
class DocumentClassifierResult:
    success: bool
    document_type: str = "UNKNOWN"
    confidence: float = 0.0
    matched_keywords: List[str] = field(default_factory=list)
    is_banking_document: bool = False


# Banking document types relevant to loan/KYC workflows
_BANKING_DOC_TYPES = {
    "AADHAAR", "PAN", "SALARY_SLIP", "BANK_STATEMENT",
    "CHEQUE", "FORM16", "GST", "RENT_AGREEMENT",
    "PROPERTY_DOCUMENT", "VEHICLE_RC", "ITR",
    "DRIVING_LICENSE", "PASSPORT", "UTILITY_BILL",
}


class DocumentClassifier:
    """
    Keyword-frequency classifier for Indian banking documents.

    Loads keyword lists from config/document_keywords.json.
    Falls back to built-in defaults if the file is absent.
    """

    def __init__(self) -> None:
        self._keywords = self._load_keywords()

    def classify(self, ocr_result: OCRResult) -> DocumentClassifierResult:
        if not ocr_result.success or not ocr_result.extracted_text.strip():
            return DocumentClassifierResult(success=False)

        text = ocr_result.extracted_text.lower()

        best_type = "UNKNOWN"
        best_match_count = 0
        best_ratio = 0.0
        best_keywords: List[str] = []

        for doc_type, keywords in self._keywords.items():
            matched = [kw for kw in keywords if kw in text]
            count = len(matched)
            ratio = count / len(keywords) if keywords else 0.0

            # Primary sort: match count; tiebreaker: ratio (favours types
            # where we matched a higher fraction of their distinctive keywords)
            if (count > best_match_count) or (
                count == best_match_count and ratio > best_ratio and count > 0
            ):
                best_match_count = count
                best_ratio = ratio
                best_type = doc_type
                best_keywords = matched

        if best_match_count == 0:
            return DocumentClassifierResult(success=True, document_type="UNKNOWN")

        confidence = round(best_ratio * 100, 2)

        return DocumentClassifierResult(
            success=True,
            document_type=best_type,
            confidence=confidence,
            matched_keywords=sorted(best_keywords),
            is_banking_document=best_type in _BANKING_DOC_TYPES,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _load_keywords(self) -> Dict[str, List[str]]:
        if _CONFIG_PATH.exists():
            try:
                with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    logger.info("Loaded document keywords from %s", _CONFIG_PATH)
                    return data
            except Exception as exc:
                logger.warning(
                    "Failed to load %s: %s — using built-in defaults.",
                    _CONFIG_PATH, exc,
                )
        return _DEFAULT_KEYWORDS

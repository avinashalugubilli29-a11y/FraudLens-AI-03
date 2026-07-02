"""
modules/adhar_parser.py

Aadhaar card field extraction and validation.

This module was present in the original project but never called from
the analysis pipeline. Phase 2 wires it into 3_Analysis.py and
document_rules.py.

Provides:
  - Aadhaar number format validation (12 digits, Verhoeff check digit)
  - Field extraction (name, DOB, gender, address, VID)
  - Masking detection (first 8 digits masked — virtual ID format)
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)

# Verhoeff algorithm tables for Aadhaar check digit validation
_VERHOEFF_D = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 2, 3, 4, 0, 6, 7, 8, 9, 5],
    [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
    [3, 4, 0, 1, 2, 8, 9, 5, 6, 7],
    [4, 0, 1, 2, 3, 9, 5, 6, 7, 8],
    [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
    [6, 5, 9, 8, 7, 1, 0, 4, 3, 2],
    [7, 6, 5, 9, 8, 2, 1, 0, 4, 3],
    [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
    [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
]

_VERHOEFF_P = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
    [1, 5, 7, 6, 2, 8, 3, 0, 9, 4],
    [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
    [8, 9, 1, 6, 0, 4, 3, 5, 2, 7],
    [9, 4, 5, 3, 1, 2, 6, 8, 7, 0],
    [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
    [2, 7, 9, 3, 8, 0, 6, 4, 1, 5],
    [7, 0, 4, 6, 9, 1, 3, 2, 5, 8],
]

_VERHOEFF_INV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


@dataclass
class AadhaarParseResult:
    success: bool
    aadhaar_number: Optional[str] = None
    is_valid_format: bool = False
    is_valid_checksum: bool = False
    is_masked: bool = False           # True if first 8 digits are X/masked
    is_virtual_id: bool = False       # 16-digit VID
    name: Optional[str] = None
    dob: Optional[str] = None
    gender: Optional[str] = None
    address: Optional[str] = None
    vid: Optional[str] = None
    issues: List[str] = field(default_factory=list)


class AadhaarParser:
    """
    Parses and validates Aadhaar card OCR text.

    Aadhaar number rules:
      - 12 digits
      - First digit is never 0 or 1
      - Passes Verhoeff check digit algorithm
      - May appear masked (XXXX XXXX 1234) on downloaded e-Aadhaar
    """

    def parse(self, ocr_text: str) -> AadhaarParseResult:
        if not ocr_text or not ocr_text.strip():
            return AadhaarParseResult(
                success=False,
                issues=["No OCR text provided for Aadhaar parsing."],
            )

        text = ocr_text

        # ---- Extract Aadhaar number ----
        aadhaar_num, is_masked = self._extract_aadhaar_number(text)

        # ---- Extract VID (16-digit Virtual ID) ----
        vid = self._extract_vid(text)

        issues: List[str] = []
        is_valid_format = False
        is_valid_checksum = False

        if aadhaar_num:
            is_valid_format = self._validate_format(aadhaar_num)
            if not is_valid_format:
                issues.append(
                    f"Aadhaar number '{aadhaar_num}' does not meet format requirements "
                    f"(12 digits, first digit not 0 or 1)."
                )
            elif not is_masked:
                is_valid_checksum = self._verhoeff_check(aadhaar_num)
                if not is_valid_checksum:
                    issues.append(
                        "Aadhaar number fails Verhoeff check digit validation — "
                        "the number may have been tampered with."
                    )
        else:
            issues.append("Aadhaar number not found in document text.")

        # ---- Extract other fields ----
        name = self._extract_name(text)
        dob = self._extract_dob(text)
        gender = self._extract_gender(text)
        address = self._extract_address(text)

        if not name:
            issues.append("Cardholder name not found.")
        if not dob:
            issues.append("Date of birth not found.")
        if not gender:
            issues.append("Gender not found.")

        return AadhaarParseResult(
            success=True,
            aadhaar_number=aadhaar_num,
            is_valid_format=is_valid_format,
            is_valid_checksum=is_valid_checksum,
            is_masked=is_masked,
            is_virtual_id=vid is not None,
            name=name,
            dob=dob,
            gender=gender,
            address=address,
            vid=vid,
            issues=issues,
        )

    # ------------------------------------------------------------------
    # Extraction helpers
    # ------------------------------------------------------------------

    def _extract_aadhaar_number(self, text: str):
        """Returns (aadhaar_str, is_masked)."""
        # Masked format: XXXX XXXX 1234
        masked = re.search(r"\b[Xx*]{4}\s+[Xx*]{4}\s+(\d{4})\b", text)
        if masked:
            return masked.group(1), True

        # Standard 12-digit format (with optional spaces every 4 digits)
        m = re.search(r"\b(\d{4})\s+(\d{4})\s+(\d{4})\b", text)
        if m:
            num = m.group(1) + m.group(2) + m.group(3)
            return num, False

        # Compact 12-digit
        m2 = re.search(r"\b(\d{12})\b", text)
        if m2:
            return m2.group(1), False

        return None, False

    def _extract_vid(self, text: str) -> Optional[str]:
        """Extract 16-digit Virtual ID."""
        m = re.search(r"\b(\d{4}\s\d{4}\s\d{4}\s\d{4})\b", text)
        if m:
            return m.group(1).replace(" ", "")
        m2 = re.search(r"\b(\d{16})\b", text)
        if m2:
            return m2.group(1)
        return None

    def _extract_name(self, text: str) -> Optional[str]:
        patterns = [
            r"(?:name|naam)\s*[:\-]?\s*([A-Z][a-zA-Z\s]{2,40})",
            r"(?:^|\n)([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,3})(?:\n|$)",
        ]
        for p in patterns:
            m = re.search(p, text, re.IGNORECASE | re.MULTILINE)
            if m:
                return m.group(1).strip()
        return None

    def _extract_dob(self, text: str) -> Optional[str]:
        m = re.search(
            r"(?:dob|date\s+of\s+birth|year\s+of\s+birth|जन्म\s+तिथि)"
            r"\s*[:\-/]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4}|\d{4})",
            text, re.IGNORECASE,
        )
        return m.group(1) if m else None

    def _extract_gender(self, text: str) -> Optional[str]:
        m = re.search(r"\b(male|female|transgender|पुरुष|महिला)\b", text, re.IGNORECASE)
        return m.group(1).upper() if m else None

    def _extract_address(self, text: str) -> Optional[str]:
        m = re.search(
            r"(?:address|addr|पता)\s*[:\-]?\s*(.{10,200}?)(?:\n\n|\Z)",
            text, re.IGNORECASE | re.DOTALL,
        )
        return m.group(1).strip() if m else None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_format(num: str) -> bool:
        """Basic format check: 12 digits, first digit not 0 or 1."""
        if not re.match(r"^\d{12}$", num):
            return False
        if num[0] in ("0", "1"):
            return False
        return True

    @staticmethod
    def _verhoeff_check(num: str) -> bool:
        """
        Validate Aadhaar number using the Verhoeff check digit algorithm.
        Returns True if the number is valid.
        """
        try:
            c = 0
            for i, digit in enumerate(reversed(num)):
                c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(digit)]]
            return c == 0
        except Exception:
            return False

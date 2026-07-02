"""
modules/field_extractor.py

Structured field extraction from OCR text for Indian banking documents.

Phase 6 calibration — root cause: misses employee name, gross salary,
and net salary from valid salary slips.

THREE PROBLEMS FIXED IN SALARY SLIP EXTRACTION:

Problem 1 — Table-layout OCR output:
  Real salary slips are printed as tables. When Tesseract OCR processes
  a table, it reads row-by-row or column-by-column. The label ("Gross
  Salary") and its value ("45,000") frequently end up on SEPARATE lines
  in the OCR output with no colon or separator between them:

    Original regex expected:
      "gross salary : 45,000"  (label + colon + value on one line)

    Actual OCR output:
      "Gross Salary" + newline + "45,000"   (label on line N, value on line N+1)
      or
      "Gross Salary           45,000"  (multi-space separated in a column)

  Fix: all amount patterns now match BOTH inline (label: value) AND
  next-line (label\nvalue) formats. A two-pass approach is used —
  first try the inline pattern, then fall back to the next-line pattern.

Problem 2 — Employee name regex too strict:
  Original: requires "employee name" or "name of employee" literal phrase.
  Real salary slips use: "Employee Name:", "Emp. Name:", "Name:",
  "Employee:", "Staff Name:", etc. The name itself may contain initials
  with dots (e.g. "P.K. Sharma") which the original [A-Z][a-zA-Z ]{2,50}
  pattern missed (dots not included).

  Fix: extended label list, allow dots and hyphens in name, multiple
  pattern attempts.

Problem 3 — Amount regex rejects Indian formatting variants:
  Indian salary slips use: "₹45,000", "Rs.45,000", "Rs 45,000",
  "45000.00", "45,000.00", "INR 45,000". The original strip of currency symbols and whitespace
  didn't handle "Rs." prefix, and the pattern required a decimal point.

  Fix: currency prefix stripped before the numeric pattern, and the
  decimal portion made optional.

All other document extractors (AADHAAR, PAN, BANK_STATEMENT, etc.)
are included unchanged from Phase 2/4 — only SALARY_SLIP extraction
has been recalibrated in this phase.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class FieldExtractionResult:
    success: bool
    document_type: str = "UNKNOWN"
    fields: Dict[str, Any] = field(default_factory=dict)
    missing_required: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)


# ── Regex helpers ─────────────────────────────────────────────────────────────

def _find(pattern: str, text: str, flags: int = re.IGNORECASE) -> Optional[str]:
    m = re.search(pattern, text, flags)
    return m.group(1).strip() if m else None


def _find_amount(pattern: str, text: str) -> Optional[float]:
    raw = _find(pattern, text)
    if raw is None:
        return None
    # Strip currency prefixes and formatting
    cleaned = re.sub(r"(?:rs\.?|inr|₹)\s*", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"[,\s]", "", cleaned)
    try:
        return float(cleaned)
    except ValueError:
        return None


def _find_amount_multipass(labels: List[str], text: str) -> Optional[float]:
    """
    Two-pass amount search:
      Pass 1 — inline: "Label [: -]? [Rs/₹] amount"
      Pass 2 — next-line: "Label\namount" (table OCR output)
    Labels are tried in order; first match wins.
    """
    # Build a combined label alternation
    label_pat = "|".join(re.escape(l) for l in labels)

    # Pass 1: label then optional separator then amount on same line
    inline = re.search(
        rf"(?:{label_pat})\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{{1,2}})?)",
        text,
        re.IGNORECASE,
    )
    if inline:
        raw = inline.group(1)
        cleaned = re.sub(r"[,\s]", "", raw)
        try:
            return float(cleaned)
        except ValueError:
            pass

    # Pass 2: label on its own line, amount on the very next non-empty line
    for label in labels:
        pattern = rf"(?:{re.escape(label)})\s*\n+\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{{1,2}})?)"
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            cleaned = re.sub(r"[,\s]", "", m.group(1))
            try:
                return float(cleaned)
            except ValueError:
                continue

    return None


def _find_all(pattern: str, text: str, flags: int = re.IGNORECASE) -> List[str]:
    return re.findall(pattern, text, flags)


# ── Salary Slip extractor (Phase 6 recalibration) ─────────────────────────────

def _extract_salary_slip(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}

    # ---- Employee Name ----
    # Try multiple label variants; allow dots, hyphens, initials in the name
    name_patterns = [
        r"(?:employee\s+name|emp(?:loyee)?\.?\s*name|name\s+of\s+employee"
        r"|staff\s+name|emp\.?\s+name)\s*[:\-]?\s*"
        r"([A-Z][A-Za-z\.\-\s]{2,50}?)(?:\s{2,}|\n|$)",
        # Fallback: "Name: Value" where value starts with capital
        r"(?<!\w)name\s*[:\-]\s*([A-Z][A-Za-z\.\-\s]{3,45})(?:\s{2,}|\n|$)",
    ]
    for pat in name_patterns:
        m = re.search(pat, text, re.IGNORECASE | re.MULTILINE)
        if m:
            f["employee_name"] = m.group(1).strip().rstrip("-").strip()
            break

    # ---- Employee ID ----
    f["employee_id"] = _find(
        r"(?:employee\s+(?:id|code|no\.?)|emp\.?\s*(?:id|code|no\.?)"
        r"|staff\s+(?:id|code|no\.?))\s*[:\-]?\s*([A-Z0-9\-]{3,20})",
        text,
    )

    # ---- Employer / Company Name ----
    f["employer_name"] = _find(
        r"(?:company|employer|organisation|organization|firm)\s*(?:name)?\s*[:\-]?\s*"
        r"([A-Z][a-zA-Z\s&\.\-]{2,60})(?:\n|$)",
        text,
    )

    # ---- Pay Period ----
    f["month_year"] = _find(
        r"(?:salary\s+for|pay(?:ment)?\s+period|pay\s+month|month(?:\s+of)?|for\s+the\s+month)"
        r"\s*[:\-]?\s*([A-Za-z]+[\s\-/]*\d{4})",
        text,
    )

    # ---- Earnings ----
    f["basic_pay"] = _find_amount_multipass(
        ["basic pay", "basic salary", "basic wage", "basic"],
        text,
    )

    f["hra"] = _find_amount_multipass(
        ["house rent allowance", "hra", "h.r.a."],
        text,
    )

    f["special_allowance"] = _find_amount_multipass(
        ["special allowance", "special all.", "spl. allowance"],
        text,
    )

    # Gross Salary — most important, most variants
    f["gross_salary"] = _find_amount_multipass(
        [
            "gross salary", "gross pay", "gross earnings",
            "total earnings", "total gross", "gross ctc",
            "total emoluments", "gross emoluments",
        ],
        text,
    )

    # ---- Deductions ----
    f["pf_deduction"] = _find_amount_multipass(
        ["provident fund", "p.f.", "pf deduction", "epf", "e.p.f."],
        text,
    )

    f["tds_deduction"] = _find_amount_multipass(
        ["tds", "t.d.s.", "income tax", "it deduction"],
        text,
    )

    f["total_deductions"] = _find_amount_multipass(
        [
            "total deductions", "deductions total", "total deduction",
            "net deductions", "total deductions:",
        ],
        text,
    )

    # Net Salary — most important, most variants
    f["net_salary"] = _find_amount_multipass(
        [
            "net salary", "net pay", "take home pay", "take home",
            "net take home", "amount payable", "net amount",
            "salary payable", "net payable",
        ],
        text,
    )

    return f


# ── All other document extractors (unchanged from Phase 2/4) ──────────────────

def _extract_aadhaar(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    raw_numbers = _find_all(r"\b(\d{4}\s\d{4}\s\d{4})\b", text)
    if raw_numbers:
        f["aadhaar_number"] = raw_numbers[0].replace(" ", "")
    f["name"] = _find(r"(?:name|naam)\s*[:\-]?\s*([A-Z][a-zA-Z\s]{2,40})", text)
    f["dob"]  = _find(
        r"(?:dob|date\s+of\s+birth|year\s+of\s+birth)\s*[:\-/]?\s*"
        r"(\d{2}[/\-]\d{2}[/\-]\d{4}|\d{4})", text,
    )
    f["gender"]  = _find(r"\b(male|female|transgender)\b", text)
    f["address"] = _find(
        r"(?:address|addr)\s*[:\-]?\s*(.{10,120}?)(?:\n|$)",
        text, re.IGNORECASE | re.DOTALL,
    )
    return f


def _extract_pan(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["pan_number"]   = _find(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", text)
    f["name"]         = _find(r"(?:name|naam)\s*[:\-]?\s*([A-Z][a-zA-Z\s]{2,40})", text)
    f["father_name"]  = _find(r"father(?:\'s)?\s+name\s*[:\-]?\s*([A-Z][a-zA-Z\s]{2,40})", text)
    f["dob"]          = _find(
        r"(?:dob|date\s+of\s+birth)\s*[:\-/]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text,
    )
    return f


def _extract_bank_statement(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["account_holder"] = _find(
        r"(?:account\s+holder|customer\s+name|name)\s*[:\-]?\s*"
        r"([A-Z][a-zA-Z\s\.]{2,50})", text,
    )
    f["account_number"] = _find(
        r"(?:account\s+(?:no\.?|number)|a/?c\s+(?:no\.?|number))\s*[:\-]?\s*"
        r"([X\d\s\-]{8,20})", text,
    )
    f["ifsc_code"] = _find(r"\b([A-Z]{4}0[A-Z0-9]{6})\b", text)
    f["branch"] = _find(
        r"(?:branch\s+(?:name|code)?|branch)\s*[:\-]?\s*([A-Za-z\s,\-\.]{3,60})", text,
    )
    f["statement_period"] = _find(
        r"(?:statement\s+period|from\s+date|period)\s*[:\-]?\s*"
        r"(\d{2}[/\-]\d{2}[/\-]\d{4}\s+to\s+\d{2}[/\-]\d{2}[/\-]\d{4})",
        text, re.IGNORECASE,
    )
    f["opening_balance"] = _find_amount(
        r"(?:opening\s+balance|open(?:ing)?\s+bal\.?)\s*[:\-]?\s*"
        r"(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    f["closing_balance"] = _find_amount(
        r"(?:closing\s+balance|clos(?:ing)?\s+bal\.?)\s*[:\-]?\s*"
        r"(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    tx_lines = _find_all(r"\d{2}[/\-]\d{2}[/\-]\d{2,4}\s+.+?\s+[\d,]+\.\d{2}", text)
    f["transaction_count"] = len(tx_lines)
    return f


def _extract_cheque(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["cheque_number"] = _find(r"\b(\d{6})\b", text)
    f["amount_numeric"] = _find_amount(
        r"(?:rs\.?|inr|₹|rupees?)\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    f["amount_words"] = _find(
        r"(?:rupees?|amount\s+in\s+words?)\s*[:\-]?\s*([A-Za-z\s]+?)(?:only|$)", text,
    )
    f["payee"]    = _find(
        r"(?:pay\s+to|pay\s+to\s+the\s+order\s+of|payee)\s*[:\-]?\s*"
        r"([A-Z][a-zA-Z\s\.&]{2,60})", text,
    )
    f["date"]     = _find(r"(?:date|dt\.?)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text)
    f["micr_code"] = _find(r"\b(\d{9})\b", text)
    f["ifsc_code"] = _find(r"\b([A-Z]{4}0[A-Z0-9]{6})\b", text)
    f["bank_name"] = _find(r"(?:bank\s+of|drawn\s+on|bank)\s+([A-Za-z\s]{3,40})", text)
    return f


def _extract_form16(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["assessment_year"] = _find(
        r"assessment\s+year\s*[:\-]?\s*(\d{4}\s*[-–]\s*\d{2,4})", text,
    )
    f["employee_pan"] = _find(
        r"pan\s+of\s+(?:employee|deductee)\s*[:\-]?\s*([A-Z]{5}\d{4}[A-Z])", text,
    )
    f["employer_pan"] = _find(
        r"pan\s+of\s+(?:employer|deductor)\s*[:\-]?\s*([A-Z]{5}\d{4}[A-Z])", text,
    )
    f["employer_tan"] = _find(
        r"tan\s*(?:of\s+(?:employer|deductor))?\s*[:\-]?\s*([A-Z]{4}\d{5}[A-Z])", text,
    )
    f["gross_salary"] = _find_amount(
        r"gross\s+salary\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    f["total_tds"] = _find_amount(
        r"(?:total\s+tds|tax\s+deducted)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    f["taxable_income"] = _find_amount(
        r"(?:taxable\s+income|income\s+chargeable)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    return f


def _extract_gst(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["gstin_supplier"] = _find(
        r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1})\b", text,
    )
    f["invoice_number"] = _find(
        r"(?:invoice\s+(?:no\.?|number)|bill\s+no\.?)\s*[:\-]?\s*([A-Z0-9/\-]{3,20})", text,
    )
    f["invoice_date"] = _find(
        r"(?:invoice\s+date|date)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text,
    )
    f["taxable_value"] = _find_amount(
        r"(?:taxable\s+value|taxable\s+amount)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    f["sgst"]  = _find_amount(r"sgst\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text)
    f["cgst"]  = _find_amount(r"cgst\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text)
    f["igst"]  = _find_amount(r"igst\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text)
    f["total_amount"] = _find_amount(
        r"(?:total\s+(?:amount|value)|grand\s+total)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    return f


def _extract_rent_agreement(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["landlord_name"] = _find(
        r"(?:lessor|landlord|owner)\s*[:\-]?\s*([A-Z][a-zA-Z\s\.]{2,50})", text,
    )
    f["tenant_name"] = _find(
        r"(?:lessee|tenant|renter)\s*[:\-]?\s*([A-Z][a-zA-Z\s\.]{2,50})", text,
    )
    f["monthly_rent"] = _find_amount_multipass(
        ["monthly rent", "rent per month", "monthly rental", "rent amount"], text,
    )
    f["security_deposit"] = _find_amount_multipass(
        ["security deposit", "advance", "caution deposit"], text,
    )
    f["lease_start"] = _find(
        r"(?:commencement|start\s+date|from)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text,
    )
    f["lease_end"] = _find(
        r"(?:expiry|end\s+date|to|until)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text,
    )
    f["property_address"] = _find(
        r"(?:property\s+(?:address|located\s+at)|premises)\s*[:\-]?\s*(.{10,120}?)(?:\n|$)",
        text, re.IGNORECASE | re.DOTALL,
    )
    return f


def _extract_property_document(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["vendor_name"]  = _find(r"(?:vendor|seller|transferor)\s*[:\-]?\s*([A-Z][a-zA-Z\s\.]{2,50})", text)
    f["vendee_name"]  = _find(r"(?:vendee|buyer|purchaser|transferee)\s*[:\-]?\s*([A-Z][a-zA-Z\s\.]{2,50})", text)
    f["sale_amount"]  = _find_amount_multipass(["sale consideration", "sale amount", "consideration"], text)
    f["stamp_duty"]   = _find_amount_multipass(["stamp duty"], text)
    f["registration_number"] = _find(
        r"(?:registration\s+(?:no\.?|number)|doc\.?\s+no\.?)\s*[:\-]?\s*([A-Z0-9/\-]{4,20})", text,
    )
    f["survey_number"] = _find(
        r"(?:survey\s+(?:no\.?|number)|plot\s+(?:no\.?|number))\s*[:\-]?\s*([A-Z0-9/\-]{2,20})", text,
    )
    f["area"] = _find(
        r"(?:area|extent|total\s+area)\s*[:\-]?\s*([\d,\.]+\s*(?:sq\.?\s*(?:ft|m|yard|meter|feet)))", text,
    )
    return f


def _extract_vehicle_rc(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["registration_number"] = _find(r"\b([A-Z]{2}\s*\d{2}\s*[A-Z]{1,2}\s*\d{4})\b", text)
    f["chassis_number"] = _find(r"(?:chassis\s+(?:no\.?|number))\s*[:\-]?\s*([A-Z0-9]{17})", text)
    f["engine_number"]  = _find(r"(?:engine\s+(?:no\.?|number))\s*[:\-]?\s*([A-Z0-9]{8,20})", text)
    f["owner_name"]     = _find(
        r"(?:owner|registered\s+owner|owner(?:'s)?\s+name)\s*[:\-]?\s*([A-Z][a-zA-Z\s\.]{2,50})", text,
    )
    f["vehicle_class"]  = _find(r"(?:vehicle\s+class|class\s+of\s+vehicle)\s*[:\-]?\s*([A-Za-z0-9\s]{2,30})", text)
    f["fuel_type"]      = _find(r"(?:fuel\s+type|fuel)\s*[:\-]?\s*(petrol|diesel|electric|cng|lpg)", text)
    f["rto_code"]       = _find(r"\b([A-Z]{2}\d{2})\b", text)
    return f


def _extract_utility_bill(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["consumer_name"]   = _find(
        r"(?:consumer\s+name|customer\s+name|name)\s*[:\-]?\s*([A-Z][a-zA-Z\s\.]{2,50})", text,
    )
    f["consumer_number"] = _find(
        r"(?:consumer\s+(?:no\.?|number)|account\s+(?:no\.?|number))\s*[:\-]?\s*(\d{6,15})", text,
    )
    f["bill_date"] = _find(
        r"(?:bill\s+date|date\s+of\s+bill|billing\s+date)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text,
    )
    f["due_date"] = _find(
        r"(?:due\s+date|last\s+date\s+of\s+payment)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text,
    )
    f["amount_due"] = _find_amount_multipass(
        ["amount due", "amount payable", "total amount", "net payable", "total due"], text,
    )
    f["meter_reading"] = _find(r"(?:meter\s+reading|present\s+reading)\s*[:\-]?\s*(\d+)", text)
    f["address"] = _find(
        r"(?:service\s+address|address|installation\s+address)\s*[:\-]?\s*(.{10,120}?)(?:\n|$)",
        text, re.IGNORECASE | re.DOTALL,
    )
    return f


def _extract_passport(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["passport_number"] = _find(r"\b([A-Z]\d{7})\b", text)
    f["surname"]       = _find(r"(?:surname|last\s+name)\s*[:\-]?\s*([A-Z][a-zA-Z\s]{1,40})", text)
    f["given_names"]   = _find(r"(?:given\s+names?|first\s+name)\s*[:\-]?\s*([A-Z][a-zA-Z\s]{1,40})", text)
    f["nationality"]   = _find(r"(?:nationality)\s*[:\-]?\s*([A-Za-z\s]{3,30})", text)
    f["dob"]           = _find(r"(?:date\s+of\s+birth|dob)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text)
    f["date_of_issue"] = _find(r"(?:date\s+of\s+issue|issue\s+date)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text)
    f["date_of_expiry"] = _find(
        r"(?:date\s+of\s+expiry|expiry\s+date|valid\s+till)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text,
    )
    f["place_of_birth"] = _find(r"(?:place\s+of\s+birth)\s*[:\-]?\s*([A-Za-z\s,]{3,40})", text)
    f["place_of_issue"] = _find(r"(?:place\s+of\s+issue)\s*[:\-]?\s*([A-Za-z\s,]{3,40})", text)
    return f


def _extract_driving_license(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["dl_number"] = (
        _find(r"\b([A-Z]{2}\d{2}\s*\d{4}\s*\d{7})\b", text)
        or _find(
            r"(?:dl\s+(?:no\.?|number)|licence\s+(?:no\.?|number))\s*[:\-]?\s*([A-Z0-9\-\s]{8,20})", text,
        )
    )
    f["holder_name"] = _find(
        r"(?:name|holder(?:'s)?\s+name)\s*[:\-]?\s*([A-Z][a-zA-Z\s\.]{2,50})", text,
    )
    f["dob"]         = _find(r"(?:dob|date\s+of\s+birth)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text)
    f["issue_date"]  = _find(
        r"(?:date\s+of\s+issue|issue\s+date|doi)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text,
    )
    f["valid_till"]  = _find(
        r"(?:valid\s+till|validity|expiry|valid\s+upto)\s*[:\-]?\s*(\d{2}[/\-]\d{2}[/\-]\d{4})", text,
    )
    f["vehicle_class"] = _find(
        r"(?:class\s+of\s+vehicle|vehicle\s+class)\s*[:\-]?\s*([A-Z0-9,\s]{2,30})", text,
    )
    f["rto"] = _find(
        r"(?:issuing\s+authority|rto|transport\s+authority)\s*[:\-]?\s*([A-Za-z\s,\-\.]{3,60})", text,
    )
    return f


def _extract_itr(text: str) -> Dict[str, Any]:
    f: Dict[str, Any] = {}
    f["pan"]              = _find(r"\b([A-Z]{5}\d{4}[A-Z])\b", text)
    f["assessment_year"]  = _find(
        r"assessment\s+year\s*[:\-]?\s*(\d{4}\s*[-–]\s*\d{2,4})", text,
    )
    f["gross_total_income"] = _find_amount(
        r"gross\s+total\s+income\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    f["total_deductions"] = _find_amount(
        r"total\s+deductions?\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    f["taxable_income"]   = _find_amount(
        r"(?:taxable\s+income|total\s+income)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    f["tax_payable"]      = _find_amount(
        r"tax\s+payable\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    f["refund"]           = _find_amount(
        r"refund\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)", text,
    )
    f["acknowledgement_number"] = _find(
        r"acknowledgement\s+(?:no\.?|number)\s*[:\-]?\s*(\d{12,15})", text,
    )
    return f


# ── Dispatcher ────────────────────────────────────────────────────────────────

_EXTRACTORS = {
    "AADHAAR":           _extract_aadhaar,
    "PAN":               _extract_pan,
    "SALARY_SLIP":       _extract_salary_slip,
    "BANK_STATEMENT":    _extract_bank_statement,
    "CHEQUE":            _extract_cheque,
    "FORM16":            _extract_form16,
    "GST":               _extract_gst,
    "RENT_AGREEMENT":    _extract_rent_agreement,
    "PROPERTY_DOCUMENT": _extract_property_document,
    "VEHICLE_RC":        _extract_vehicle_rc,
    "UTILITY_BILL":      _extract_utility_bill,
    "PASSPORT":          _extract_passport,
    "DRIVING_LICENSE":   _extract_driving_license,
    "ITR":               _extract_itr,
}

_REQUIRED_FIELDS: Dict[str, List[str]] = {
    "AADHAAR":           ["aadhaar_number", "name", "dob"],
    "PAN":               ["pan_number", "name"],
    "SALARY_SLIP":       ["gross_salary", "net_salary", "employee_name"],
    "BANK_STATEMENT":    ["account_number", "opening_balance", "closing_balance"],
    "CHEQUE":            ["cheque_number", "amount_numeric", "payee"],
    "FORM16":            ["assessment_year", "gross_salary", "total_tds"],
    "GST":               ["gstin_supplier", "invoice_number", "total_amount"],
    "RENT_AGREEMENT":    ["landlord_name", "tenant_name", "monthly_rent"],
    "PROPERTY_DOCUMENT": ["vendor_name", "vendee_name", "sale_amount"],
    "VEHICLE_RC":        ["registration_number", "owner_name", "chassis_number"],
    "UTILITY_BILL":      ["consumer_number", "amount_due", "bill_date"],
    "PASSPORT":          ["passport_number", "surname", "dob", "date_of_expiry"],
    "DRIVING_LICENSE":   ["dl_number", "holder_name", "valid_till"],
    "ITR":               ["pan", "assessment_year", "taxable_income"],
}


class FieldExtractor:
    """
    Extracts structured named fields from OCR text based on document type.
    """

    def extract(self, document_type: str, ocr_text: str) -> FieldExtractionResult:
        if not ocr_text or not ocr_text.strip():
            return FieldExtractionResult(
                success=False,
                document_type=document_type,
                issues=["No OCR text available for field extraction."],
            )

        extractor_fn = _EXTRACTORS.get(document_type)
        if extractor_fn is None:
            return FieldExtractionResult(
                success=False,
                document_type=document_type,
                issues=[f"No field extractor defined for document type: {document_type}"],
            )

        try:
            raw_fields = extractor_fn(ocr_text)
            # Remove None values for cleaner output
            fields = {k: v for k, v in raw_fields.items() if v is not None}

            required = _REQUIRED_FIELDS.get(document_type, [])
            missing  = [f for f in required if not fields.get(f)]

            issues: List[str] = []
            if missing:
                issues.append(
                    f"Could not extract required fields: {', '.join(missing)}. "
                    f"OCR quality or document layout may be causing this."
                )

            return FieldExtractionResult(
                success=True,
                document_type=document_type,
                fields=fields,
                missing_required=missing,
                issues=issues,
            )

        except Exception as exc:
            logger.error(
                "Field extraction failed for %s: %s", document_type, exc, exc_info=True,
            )
            return FieldExtractionResult(
                success=False,
                document_type=document_type,
                issues=[f"Field extraction error: {exc}"],
            )

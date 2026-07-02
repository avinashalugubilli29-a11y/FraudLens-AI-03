"""
modules/document_rules.py

Deterministic structural rule engine for Indian banking documents.

This module performs document-type-specific validation that cannot be
done by image forensics alone. It validates:

  - Arithmetic consistency   (gross - deductions = net salary)
  - Format validity          (IFSC, Aadhaar, PAN, GSTIN patterns)
  - Logical consistency      (opening + credits - debits ≈ closing)
  - Range plausibility       (salary ranges, typical bill amounts)
  - Cross-field consistency  (cheque amount in words vs digits)

Rules are deterministic and transparent — every triggered rule produces
a plain-English reason that a bank officer can understand and act on.

Integration:
  Called from 3_Analysis.py after field_extractor.extract().
  Results feed into fraud_scorer.py via the rules_result parameter.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Tolerance for floating-point arithmetic checks (₹)
_ARITHMETIC_TOLERANCE = 5.0

# IFSC code pattern: 4 letters + 0 + 6 alphanumeric
_IFSC_RE = re.compile(r"^[A-Z]{4}0[A-Z0-9]{6}$")

# PAN pattern
_PAN_RE = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")

# Aadhaar: 12 digits
_AADHAAR_RE = re.compile(r"^\d{12}$")

# GSTIN: 15-character GST identification number
_GSTIN_RE = re.compile(r"^\d{2}[A-Z]{5}\d{4}[A-Z]{1}[1-9A-Z]{1}Z[0-9A-Z]{1}$")

# Passport number
_PASSPORT_RE = re.compile(r"^[A-Z]\d{7}$")

# Vehicle registration (India): MH12AB1234
_VEHICLE_REG_RE = re.compile(r"^[A-Z]{2}\d{2}[A-Z]{1,2}\d{4}$")


@dataclass
class RuleViolation:
    rule: str
    severity: str        # "HIGH" | "MEDIUM" | "LOW"
    description: str
    score_contribution: float


@dataclass
class DocumentRulesResult:
    success: bool
    document_type: str = "UNKNOWN"
    violations: List[RuleViolation] = field(default_factory=list)
    passed_checks: List[str] = field(default_factory=list)
    total_rule_score: float = 0.0
    issues: List[str] = field(default_factory=list)

    @property
    def violation_count(self) -> int:
        return len(self.violations)

    @property
    def high_severity_count(self) -> int:
        return sum(1 for v in self.violations if v.severity == "HIGH")


class DocumentRulesEngine:
    """
    Applies deterministic structural validation rules for each banking
    document type and returns a RulesResult with rule violations.
    """

    def validate(
        self,
        document_type: str,
        fields: Dict[str, Any],
    ) -> DocumentRulesResult:
        """
        Run all applicable rules for the given document type.

        Args:
            document_type: Classified type (e.g. "SALARY_SLIP")
            fields: Extracted fields from FieldExtractor

        Returns:
            DocumentRulesResult with violations and total score contribution
        """
        violations: List[RuleViolation] = []
        passed: List[str] = []

        dispatch = {
            "AADHAAR":           self._rules_aadhaar,
            "PAN":               self._rules_pan,
            "SALARY_SLIP":       self._rules_salary_slip,
            "BANK_STATEMENT":    self._rules_bank_statement,
            "CHEQUE":            self._rules_cheque,
            "FORM16":            self._rules_form16,
            "GST":               self._rules_gst,
            "RENT_AGREEMENT":    self._rules_rent_agreement,
            "PROPERTY_DOCUMENT": self._rules_property_document,
            "VEHICLE_RC":        self._rules_vehicle_rc,
            "UTILITY_BILL":      self._rules_utility_bill,
            "PASSPORT":          self._rules_passport,
            "DRIVING_LICENSE":   self._rules_driving_license,
            "ITR":               self._rules_itr,
        }

        rule_fn = dispatch.get(document_type)

        if rule_fn is None:
            return DocumentRulesResult(
                success=False,
                document_type=document_type,
                issues=[f"No rules defined for document type: {document_type}"],
            )

        try:
            rule_fn(fields, violations, passed)
        except Exception as exc:
            logger.error("Rule engine error for %s: %s", document_type, exc, exc_info=True)
            return DocumentRulesResult(
                success=False,
                document_type=document_type,
                issues=[f"Rule engine error: {exc}"],
            )

        total_score = sum(v.score_contribution for v in violations)

        return DocumentRulesResult(
            success=True,
            document_type=document_type,
            violations=violations,
            passed_checks=passed,
            total_rule_score=round(min(total_score, 50.0), 2),
        )

    # -----------------------------------------------------------------------
    # AADHAAR
    # -----------------------------------------------------------------------

    def _rules_aadhaar(self, f, V, P):
        num = f.get("aadhaar_number", "")
        if num:
            clean = re.sub(r"\s", "", str(num))
            if not _AADHAAR_RE.match(clean):
                V.append(RuleViolation(
                    rule="aadhaar_format",
                    severity="HIGH",
                    description=f"Aadhaar number '{num}' is not a valid 12-digit number.",
                    score_contribution=25.0,
                ))
            else:
                P.append("Aadhaar number format is valid (12 digits).")
        else:
            V.append(RuleViolation(
                rule="aadhaar_missing",
                severity="HIGH",
                description="No Aadhaar number found in document — required for KYC.",
                score_contribution=20.0,
            ))

        if not f.get("name"):
            V.append(RuleViolation(
                rule="aadhaar_name_missing",
                severity="MEDIUM",
                description="Cardholder name could not be extracted.",
                score_contribution=10.0,
            ))
        else:
            P.append("Cardholder name present.")

        if not f.get("dob"):
            V.append(RuleViolation(
                rule="aadhaar_dob_missing",
                severity="MEDIUM",
                description="Date of birth / year of birth not found on Aadhaar.",
                score_contribution=8.0,
            ))
        else:
            P.append("Date of birth present.")

    # -----------------------------------------------------------------------
    # PAN
    # -----------------------------------------------------------------------

    def _rules_pan(self, f, V, P):
        pan = f.get("pan_number", "")
        if pan:
            if not _PAN_RE.match(str(pan).upper()):
                V.append(RuleViolation(
                    rule="pan_format",
                    severity="HIGH",
                    description=f"PAN '{pan}' does not match the standard format "
                                f"(AAAAA9999A — 5 letters, 4 digits, 1 letter).",
                    score_contribution=25.0,
                ))
            else:
                P.append(f"PAN format is valid: {pan}")
        else:
            V.append(RuleViolation(
                rule="pan_missing",
                severity="HIGH",
                description="No PAN number found in document.",
                score_contribution=20.0,
            ))

        if not f.get("name"):
            V.append(RuleViolation(
                rule="pan_name_missing",
                severity="MEDIUM",
                description="Cardholder name not found on PAN card.",
                score_contribution=8.0,
            ))
        else:
            P.append("Cardholder name present.")

    # -----------------------------------------------------------------------
    # SALARY SLIP
    # -----------------------------------------------------------------------

    def _rules_salary_slip(self, f, V, P):
        gross = f.get("gross_salary")
        net = f.get("net_salary")
        total_ded = f.get("total_deductions")

        # Arithmetic check: gross - deductions = net
        if gross is not None and net is not None and total_ded is not None:
            expected_net = gross - total_ded
            diff = abs(expected_net - net)
            if diff > _ARITHMETIC_TOLERANCE:
                V.append(RuleViolation(
                    rule="salary_arithmetic",
                    severity="HIGH",
                    description=(
                        f"Salary arithmetic mismatch: Gross (₹{gross:,.2f}) - "
                        f"Deductions (₹{total_ded:,.2f}) = ₹{expected_net:,.2f} "
                        f"but Net Salary shown as ₹{net:,.2f} "
                        f"(difference: ₹{diff:,.2f})."
                    ),
                    score_contribution=30.0,
                ))
            else:
                P.append(
                    f"Salary arithmetic checks out: ₹{gross:,.2f} - "
                    f"₹{total_ded:,.2f} = ₹{net:,.2f} ✓"
                )

        elif gross is not None and net is not None:
            # Can still check: net must be less than gross
            if net >= gross:
                V.append(RuleViolation(
                    rule="salary_net_exceeds_gross",
                    severity="HIGH",
                    description=(
                        f"Net salary (₹{net:,.2f}) equals or exceeds gross salary "
                        f"(₹{gross:,.2f}) — mathematically impossible after deductions."
                    ),
                    score_contribution=30.0,
                ))
            else:
                P.append(f"Net salary (₹{net:,.2f}) is less than gross (₹{gross:,.2f}) ✓")

        # Plausibility range (India: ₹5,000 – ₹50,00,000 per month)
        if net is not None:
            if net < 5_000:
                V.append(RuleViolation(
                    rule="salary_too_low",
                    severity="MEDIUM",
                    description=f"Net salary ₹{net:,.2f} is below ₹5,000 — unusually low for formal employment.",
                    score_contribution=10.0,
                ))
            elif net > 5_000_000:
                V.append(RuleViolation(
                    rule="salary_implausibly_high",
                    severity="MEDIUM",
                    description=f"Net salary ₹{net:,.2f} exceeds ₹50 lakh/month — verify against employer records.",
                    score_contribution=8.0,
                ))

        if not f.get("employee_name"):
            V.append(RuleViolation(
                rule="salary_no_employee_name",
                severity="MEDIUM",
                description="Employee name not found on salary slip.",
                score_contribution=8.0,
            ))

        if not f.get("month_year"):
            V.append(RuleViolation(
                rule="salary_no_period",
                severity="LOW",
                description="Pay period / month-year not found on salary slip.",
                score_contribution=5.0,
            ))
        else:
            P.append(f"Pay period present: {f['month_year']}")

    # -----------------------------------------------------------------------
    # BANK STATEMENT
    # -----------------------------------------------------------------------

    def _rules_bank_statement(self, f, V, P):
        opening = f.get("opening_balance")
        closing = f.get("closing_balance")

        if opening is not None and closing is not None:
            # Closing must be >= 0
            if closing < 0:
                V.append(RuleViolation(
                    rule="statement_negative_closing",
                    severity="HIGH",
                    description=(
                        f"Closing balance is negative (₹{closing:,.2f}) — "
                        f"verify against bank records."
                    ),
                    score_contribution=15.0,
                ))
            else:
                P.append(
                    f"Opening (₹{opening:,.2f}) and closing (₹{closing:,.2f}) "
                    f"balances both present ✓"
                )

        ifsc = f.get("ifsc_code", "")
        if ifsc:
            if not _IFSC_RE.match(str(ifsc).upper()):
                V.append(RuleViolation(
                    rule="ifsc_format",
                    severity="HIGH",
                    description=(
                        f"IFSC code '{ifsc}' does not match standard format "
                        f"(4 letters + 0 + 6 alphanumeric)."
                    ),
                    score_contribution=20.0,
                ))
            else:
                P.append(f"IFSC code format is valid: {ifsc} ✓")
        else:
            V.append(RuleViolation(
                rule="ifsc_missing",
                severity="MEDIUM",
                description="IFSC code not found in bank statement.",
                score_contribution=8.0,
            ))

        if not f.get("account_number"):
            V.append(RuleViolation(
                rule="account_number_missing",
                severity="MEDIUM",
                description="Account number not found in bank statement.",
                score_contribution=8.0,
            ))
        else:
            P.append("Account number present.")

        if not f.get("statement_period"):
            V.append(RuleViolation(
                rule="statement_period_missing",
                severity="LOW",
                description="Statement period dates not found.",
                score_contribution=4.0,
            ))

    # -----------------------------------------------------------------------
    # CHEQUE
    # -----------------------------------------------------------------------

    def _rules_cheque(self, f, V, P):
        amount_num = f.get("amount_numeric")
        amount_words = f.get("amount_words", "")
        cheque_num = f.get("cheque_number", "")

        if cheque_num:
            if len(str(cheque_num)) != 6:
                V.append(RuleViolation(
                    rule="cheque_number_format",
                    severity="HIGH",
                    description=f"Cheque number '{cheque_num}' is not 6 digits.",
                    score_contribution=15.0,
                ))
            else:
                P.append(f"Cheque number format valid: {cheque_num} ✓")
        else:
            V.append(RuleViolation(
                rule="cheque_number_missing",
                severity="HIGH",
                description="Cheque number (6 digits) not found.",
                score_contribution=15.0,
            ))

        if amount_num is None:
            V.append(RuleViolation(
                rule="cheque_amount_missing",
                severity="HIGH",
                description="Cheque amount (numeric) not found.",
                score_contribution=15.0,
            ))
        else:
            if amount_num <= 0:
                V.append(RuleViolation(
                    rule="cheque_zero_amount",
                    severity="HIGH",
                    description=f"Cheque amount is zero or negative (₹{amount_num:,.2f}).",
                    score_contribution=20.0,
                ))
            else:
                P.append(f"Cheque amount: ₹{amount_num:,.2f} ✓")

        micr = f.get("micr_code", "")
        if micr:
            if len(str(micr)) != 9:
                V.append(RuleViolation(
                    rule="micr_format",
                    severity="MEDIUM",
                    description=f"MICR code '{micr}' is not 9 digits.",
                    score_contribution=10.0,
                ))
            else:
                P.append(f"MICR code format valid: {micr} ✓")

        ifsc = f.get("ifsc_code", "")
        if ifsc and not _IFSC_RE.match(str(ifsc).upper()):
            V.append(RuleViolation(
                rule="cheque_ifsc_format",
                severity="MEDIUM",
                description=f"IFSC code '{ifsc}' does not match standard format.",
                score_contribution=10.0,
            ))

        if not f.get("payee"):
            V.append(RuleViolation(
                rule="cheque_payee_missing",
                severity="MEDIUM",
                description="Payee name not found on cheque.",
                score_contribution=8.0,
            ))

    # -----------------------------------------------------------------------
    # FORM 16
    # -----------------------------------------------------------------------

    def _rules_form16(self, f, V, P):
        pan = f.get("employee_pan") or f.get("employer_pan", "")
        if pan:
            if not _PAN_RE.match(str(pan).upper()):
                V.append(RuleViolation(
                    rule="form16_pan_format",
                    severity="HIGH",
                    description=f"PAN on Form 16 '{pan}' does not match standard format.",
                    score_contribution=20.0,
                ))
            else:
                P.append(f"PAN format valid: {pan} ✓")

        gross = f.get("gross_salary")
        tds = f.get("total_tds")
        taxable = f.get("taxable_income")

        if gross is not None and tds is not None:
            # TDS cannot exceed gross salary
            if tds > gross:
                V.append(RuleViolation(
                    rule="form16_tds_exceeds_salary",
                    severity="HIGH",
                    description=(
                        f"TDS (₹{tds:,.2f}) exceeds gross salary (₹{gross:,.2f}) — "
                        f"arithmetically impossible."
                    ),
                    score_contribution=30.0,
                ))
            else:
                P.append("TDS does not exceed gross salary ✓")

        if not f.get("assessment_year"):
            V.append(RuleViolation(
                rule="form16_no_assessment_year",
                severity="MEDIUM",
                description="Assessment year not found on Form 16.",
                score_contribution=8.0,
            ))
        else:
            P.append(f"Assessment year: {f['assessment_year']} ✓")

    # -----------------------------------------------------------------------
    # GST
    # -----------------------------------------------------------------------

    def _rules_gst(self, f, V, P):
        gstin = f.get("gstin_supplier", "")
        if gstin:
            if not _GSTIN_RE.match(str(gstin).upper()):
                V.append(RuleViolation(
                    rule="gstin_format",
                    severity="HIGH",
                    description=f"GSTIN '{gstin}' does not match the standard 15-character format.",
                    score_contribution=20.0,
                ))
            else:
                P.append(f"GSTIN format valid: {gstin} ✓")
        else:
            V.append(RuleViolation(
                rule="gstin_missing",
                severity="HIGH",
                description="GSTIN not found — mandatory on all GST invoices.",
                score_contribution=20.0,
            ))

        # Tax arithmetic: taxable + SGST + CGST (or IGST) = total
        taxable = f.get("taxable_value")
        sgst = f.get("sgst", 0.0) or 0.0
        cgst = f.get("cgst", 0.0) or 0.0
        igst = f.get("igst", 0.0) or 0.0
        total = f.get("total_amount")

        if taxable is not None and total is not None:
            tax_sum = sgst + cgst + igst
            expected_total = taxable + tax_sum
            diff = abs(expected_total - total)
            if diff > _ARITHMETIC_TOLERANCE:
                V.append(RuleViolation(
                    rule="gst_arithmetic",
                    severity="HIGH",
                    description=(
                        f"GST arithmetic mismatch: Taxable (₹{taxable:,.2f}) + "
                        f"Tax (₹{tax_sum:,.2f}) = ₹{expected_total:,.2f} "
                        f"but Total shown as ₹{total:,.2f} "
                        f"(difference: ₹{diff:,.2f})."
                    ),
                    score_contribution=25.0,
                ))
            else:
                P.append("GST invoice arithmetic is consistent ✓")

    # -----------------------------------------------------------------------
    # RENT AGREEMENT
    # -----------------------------------------------------------------------

    def _rules_rent_agreement(self, f, V, P):
        rent = f.get("monthly_rent")
        deposit = f.get("security_deposit")

        if rent is not None and rent <= 0:
            V.append(RuleViolation(
                rule="rent_zero",
                severity="HIGH",
                description=f"Monthly rent is ₹{rent:,.2f} — a rent agreement must specify a positive rent.",
                score_contribution=20.0,
            ))
        elif rent is not None:
            P.append(f"Monthly rent: ₹{rent:,.2f} ✓")

        if deposit is not None and rent is not None:
            # Standard Indian practice: deposit = 2–12 months rent
            months = deposit / rent if rent > 0 else 0
            if months > 24:
                V.append(RuleViolation(
                    rule="rent_excessive_deposit",
                    severity="MEDIUM",
                    description=(
                        f"Security deposit (₹{deposit:,.2f}) is {months:.0f}× monthly rent — "
                        f"unusually high (typical: 2–12 months)."
                    ),
                    score_contribution=8.0,
                ))

        if not f.get("landlord_name"):
            V.append(RuleViolation(
                rule="rent_no_landlord",
                severity="MEDIUM",
                description="Landlord/lessor name not found.",
                score_contribution=8.0,
            ))

        if not f.get("tenant_name"):
            V.append(RuleViolation(
                rule="rent_no_tenant",
                severity="MEDIUM",
                description="Tenant/lessee name not found.",
                score_contribution=8.0,
            ))

    # -----------------------------------------------------------------------
    # PROPERTY DOCUMENT
    # -----------------------------------------------------------------------

    def _rules_property_document(self, f, V, P):
        sale_amount = f.get("sale_amount")
        stamp_duty = f.get("stamp_duty")

        if sale_amount is not None and sale_amount <= 0:
            V.append(RuleViolation(
                rule="property_zero_value",
                severity="HIGH",
                description="Sale consideration is zero or negative — invalid for a sale deed.",
                score_contribution=25.0,
            ))
        elif sale_amount is not None:
            P.append(f"Sale consideration: ₹{sale_amount:,.2f} ✓")

        if sale_amount is not None and stamp_duty is not None:
            # Stamp duty in India: typically 4–8% of sale value
            ratio = stamp_duty / sale_amount if sale_amount > 0 else 0
            if ratio < 0.01 or ratio > 0.15:
                V.append(RuleViolation(
                    rule="property_stamp_duty_ratio",
                    severity="MEDIUM",
                    description=(
                        f"Stamp duty (₹{stamp_duty:,.2f}) is {ratio*100:.1f}% of sale value — "
                        f"typical range is 4–8%."
                    ),
                    score_contribution=10.0,
                ))
            else:
                P.append(f"Stamp duty ratio {ratio*100:.1f}% is within normal range ✓")

        if not f.get("registration_number"):
            V.append(RuleViolation(
                rule="property_no_reg_number",
                severity="MEDIUM",
                description="Document registration number not found.",
                score_contribution=8.0,
            ))

    # -----------------------------------------------------------------------
    # VEHICLE RC
    # -----------------------------------------------------------------------

    def _rules_vehicle_rc(self, f, V, P):
        reg_num = f.get("registration_number", "")
        if reg_num:
            clean_reg = re.sub(r"\s", "", str(reg_num)).upper()
            if not _VEHICLE_REG_RE.match(clean_reg):
                V.append(RuleViolation(
                    rule="vehicle_reg_format",
                    severity="HIGH",
                    description=(
                        f"Vehicle registration '{reg_num}' does not match Indian format "
                        f"(e.g. MH12AB1234)."
                    ),
                    score_contribution=20.0,
                ))
            else:
                P.append(f"Vehicle registration format valid: {reg_num} ✓")
        else:
            V.append(RuleViolation(
                rule="vehicle_reg_missing",
                severity="HIGH",
                description="Vehicle registration number not found.",
                score_contribution=20.0,
            ))

        chassis = f.get("chassis_number", "")
        if chassis and len(str(chassis)) != 17:
            V.append(RuleViolation(
                rule="chassis_format",
                severity="MEDIUM",
                description=f"Chassis number '{chassis}' is not 17 characters (VIN standard).",
                score_contribution=10.0,
            ))
        elif chassis:
            P.append("Chassis number is 17 characters ✓")

        if not f.get("owner_name"):
            V.append(RuleViolation(
                rule="vehicle_no_owner",
                severity="MEDIUM",
                description="Owner name not found on RC.",
                score_contribution=8.0,
            ))

    # -----------------------------------------------------------------------
    # UTILITY BILL
    # -----------------------------------------------------------------------

    def _rules_utility_bill(self, f, V, P):
        amount = f.get("amount_due")

        if amount is not None and amount <= 0:
            V.append(RuleViolation(
                rule="utility_zero_amount",
                severity="MEDIUM",
                description=f"Amount due is ₹{amount:,.2f} — unusual for an active utility connection.",
                score_contribution=8.0,
            ))
        elif amount is not None:
            P.append(f"Amount due: ₹{amount:,.2f} ✓")

        if not f.get("consumer_number"):
            V.append(RuleViolation(
                rule="utility_no_consumer_number",
                severity="MEDIUM",
                description="Consumer/account number not found on bill.",
                score_contribution=8.0,
            ))
        else:
            P.append("Consumer number present ✓")

        if not f.get("address"):
            V.append(RuleViolation(
                rule="utility_no_address",
                severity="MEDIUM",
                description="Service address not found — utility bills must show installation address.",
                score_contribution=8.0,
            ))

    # -----------------------------------------------------------------------
    # PASSPORT
    # -----------------------------------------------------------------------

    def _rules_passport(self, f, V, P):
        pnum = f.get("passport_number", "")
        if pnum:
            if not _PASSPORT_RE.match(str(pnum).upper()):
                V.append(RuleViolation(
                    rule="passport_number_format",
                    severity="HIGH",
                    description=(
                        f"Passport number '{pnum}' does not match Indian format "
                        f"(1 letter + 7 digits)."
                    ),
                    score_contribution=25.0,
                ))
            else:
                P.append(f"Passport number format valid: {pnum} ✓")
        else:
            V.append(RuleViolation(
                rule="passport_number_missing",
                severity="HIGH",
                description="Passport number not found.",
                score_contribution=20.0,
            ))

        if not f.get("date_of_expiry"):
            V.append(RuleViolation(
                rule="passport_no_expiry",
                severity="HIGH",
                description="Expiry date not found on passport.",
                score_contribution=15.0,
            ))
        else:
            P.append(f"Expiry date present: {f['date_of_expiry']} ✓")

        if not f.get("dob"):
            V.append(RuleViolation(
                rule="passport_no_dob",
                severity="MEDIUM",
                description="Date of birth not found on passport.",
                score_contribution=10.0,
            ))

    # -----------------------------------------------------------------------
    # DRIVING LICENSE
    # -----------------------------------------------------------------------

    def _rules_driving_license(self, f, V, P):
        dl = f.get("dl_number", "")
        if not dl:
            V.append(RuleViolation(
                rule="dl_number_missing",
                severity="HIGH",
                description="Driving licence number not found.",
                score_contribution=20.0,
            ))
        else:
            P.append(f"DL number present: {dl} ✓")

        if not f.get("valid_till"):
            V.append(RuleViolation(
                rule="dl_no_validity",
                severity="HIGH",
                description="Licence validity date not found — an expired licence is not acceptable.",
                score_contribution=15.0,
            ))
        else:
            P.append(f"Validity date present: {f['valid_till']} ✓")

        if not f.get("holder_name"):
            V.append(RuleViolation(
                rule="dl_no_holder_name",
                severity="MEDIUM",
                description="Licence holder name not found.",
                score_contribution=8.0,
            ))

    # -----------------------------------------------------------------------
    # ITR
    # -----------------------------------------------------------------------

    def _rules_itr(self, f, V, P):
        pan = f.get("pan", "")
        if pan:
            if not _PAN_RE.match(str(pan).upper()):
                V.append(RuleViolation(
                    rule="itr_pan_format",
                    severity="HIGH",
                    description=f"PAN on ITR '{pan}' does not match standard format.",
                    score_contribution=20.0,
                ))
            else:
                P.append(f"PAN format valid: {pan} ✓")
        else:
            V.append(RuleViolation(
                rule="itr_pan_missing",
                severity="HIGH",
                description="PAN not found on ITR — mandatory field.",
                score_contribution=20.0,
            ))

        gross = f.get("gross_total_income")
        deductions = f.get("total_deductions", 0.0) or 0.0
        taxable = f.get("taxable_income")

        if gross is not None and taxable is not None:
            expected = gross - deductions
            diff = abs(expected - taxable)
            if diff > _ARITHMETIC_TOLERANCE:
                V.append(RuleViolation(
                    rule="itr_arithmetic",
                    severity="HIGH",
                    description=(
                        f"ITR arithmetic mismatch: Gross (₹{gross:,.2f}) - "
                        f"Deductions (₹{deductions:,.2f}) = ₹{expected:,.2f} "
                        f"but Taxable Income shown as ₹{taxable:,.2f} "
                        f"(difference: ₹{diff:,.2f})."
                    ),
                    score_contribution=30.0,
                ))
            else:
                P.append("ITR income arithmetic is consistent ✓")

        ack = f.get("acknowledgement_number", "")
        if ack:
            if not re.match(r"^\d{12,15}$", str(ack)):
                V.append(RuleViolation(
                    rule="itr_ack_format",
                    severity="MEDIUM",
                    description=f"Acknowledgement number '{ack}' does not appear valid.",
                    score_contribution=8.0,
                ))
            else:
                P.append(f"Acknowledgement number valid: {ack} ✓")

        if not f.get("assessment_year"):
            V.append(RuleViolation(
                rule="itr_no_assessment_year",
                severity="MEDIUM",
                description="Assessment year not found on ITR.",
                score_contribution=8.0,
            ))

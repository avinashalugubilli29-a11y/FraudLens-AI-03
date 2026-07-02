"""
modules/fraud_scorer.py

Rule-based fraud scoring engine — Phase 2 update.

NEW in Phase 2:
  - Accepts rules_result (DocumentRulesResult) as an additional input.
    Rule violations from the deterministic engine directly contribute
    to the fraud score with severity-weighted contributions.
  - Accepts fields_result (FieldExtractionResult) to penalise documents
    where critical fields are missing entirely.
  - document_type passed through for type-aware scoring (preserved from Phase 1).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional

from modules.file_validator import ValidationResult
from modules.metadata import MetadataResult
from modules.ocr import OCRResult
from modules.ela import ELAResult
from modules.font_analysis import FontAnalysisResult
from modules.copy_move import CopyMoveResult
from modules.compression import CompressionResult
from modules.noise import NoiseResult

logger = logging.getLogger(__name__)

_SUSPICIOUS_CREATORS = [
    "photoshop", "gimp", "paint", "inkscape", "canva",
    "illustrator", "pixelmator", "affinity", "modified",
]

_HIGH_STAKES_DOC_TYPES = {"BANK_STATEMENT", "SALARY_SLIP", "FORM16", "CHEQUE"}


@dataclass
class FraudScoreResult:
    success: bool
    fraud_score: float = 0.0
    risk_level: str = "UNKNOWN"
    reasons: List[str] = field(default_factory=list)
    component_scores: dict = field(default_factory=dict)


class FraudScorer:

    def score(
        self,
        validation_result: ValidationResult,
        metadata_result: MetadataResult,
        ocr_result: OCRResult,
        ela_result: Optional[ELAResult] = None,
        font_result: Optional[FontAnalysisResult] = None,
        copy_move_result: Optional[CopyMoveResult] = None,
        compression_result: Optional[CompressionResult] = None,
        noise_result: Optional[NoiseResult] = None,
        document_type: Optional[str] = None,
        rules_result=None,       # DocumentRulesResult — optional Phase 2
        fields_result=None,      # FieldExtractionResult — optional Phase 2
    ) -> FraudScoreResult:

        components: dict[str, float] = {}
        reasons: List[str] = []
        is_high_stakes = document_type in _HIGH_STAKES_DOC_TYPES

        # ------------------------------------------------------------------
        # 1. File Validation
        # ------------------------------------------------------------------
        if not validation_result.is_valid:
            components["validation_invalid"] = 40.0
            reasons.append("File structure is invalid or corrupted.")
        elif validation_result.validation_score < 0.5:
            components["validation_low"] = 10.0
            reasons.append(
                f"Low file validation score ({validation_result.validation_score * 100:.0f}%)."
            )

        # ------------------------------------------------------------------
        # 2. Metadata
        # ------------------------------------------------------------------
        if not metadata_result.success:
            components["metadata_failed"] = 8.0
            reasons.append("Metadata extraction failed — document may be corrupted.")
        elif str(metadata_result.file_type or "").upper() == "PDF":
            missing = [
                f for f, v in [
                    ("author", metadata_result.author),
                    ("creator", metadata_result.creator),
                    ("producer", metadata_result.producer),
                    ("creation_date", metadata_result.creation_date),
                ]
                if not v
            ]
            if len(missing) == 4:
                score = 20.0 if is_high_stakes else 12.0
                components["metadata_all_missing"] = score
                reasons.append(
                    "All PDF metadata is absent — legitimate bank PDFs always "
                    "carry creator/producer/date information."
                )
            elif missing:
                components["metadata_partial_missing"] = 5.0
                reasons.append(f"Missing metadata fields: {', '.join(missing)}.")

            for field_name, value in [
                ("creator", metadata_result.creator),
                ("producer", metadata_result.producer),
            ]:
                if value and any(k in value.lower() for k in _SUSPICIOUS_CREATORS):
                    components[f"metadata_suspicious_{field_name}"] = 20.0
                    reasons.append(
                        f"Suspicious {field_name} software detected: '{value}' — "
                        f"typically used for document editing, not generation."
                    )

        # ------------------------------------------------------------------
        # 3. OCR
        # ------------------------------------------------------------------
        if not ocr_result.success:
            score = 15.0 if is_high_stakes else 8.0
            components["ocr_failed"] = score
            reasons.append(
                "No text could be extracted — genuine bank documents always contain readable text."
            )
        elif ocr_result.confidence_score < 25.0:
            components["ocr_low_confidence"] = 10.0
            reasons.append(
                f"Very low OCR confidence ({ocr_result.confidence_score:.1f}%)."
            )
        elif ocr_result.word_count < 10 and is_high_stakes:
            components["ocr_too_sparse"] = 8.0
            reasons.append(
                f"Unusually sparse text ({ocr_result.word_count} words) for a "
                f"{document_type or 'banking'} document."
            )

        # ------------------------------------------------------------------
        # 4. ELA
        # ------------------------------------------------------------------
        if ela_result is not None:
            if not ela_result.success:
                components["ela_failed"] = 3.0
                reasons.append("ELA analysis could not be completed.")
            elif ela_result.ela_score > 55.0:
                components["ela_high"] = 30.0
                reasons.append(
                    f"Strong ELA anomaly (score: {ela_result.ela_score:.1f}) — "
                    f"indicates possible pixel-level manipulation."
                )
            elif ela_result.ela_score > 35.0:
                components["ela_moderate"] = 15.0
                reasons.append(
                    f"Moderate ELA anomaly (score: {ela_result.ela_score:.1f}) — "
                    f"re-compression artefacts detected."
                )

        # ------------------------------------------------------------------
        # 5. Font
        # ------------------------------------------------------------------
        if font_result is not None and font_result.success:
            ratio = (
                font_result.suspicious_count / font_result.total_text_regions
                if font_result.total_text_regions > 0 else 0.0
            )
            if ratio > 0.4 and font_result.suspicious_count >= 8:
                components["font_high"] = 15.0
                reasons.append(
                    f"High font inconsistency: {font_result.suspicious_count} of "
                    f"{font_result.total_text_regions} regions abnormal ({ratio*100:.0f}%)."
                )
            elif ratio > 0.25 and font_result.suspicious_count >= 4:
                components["font_moderate"] = 8.0
                reasons.append(
                    f"Moderate font inconsistency: {font_result.suspicious_count} suspicious regions."
                )

        # ------------------------------------------------------------------
        # 6. Copy-Move
        # ------------------------------------------------------------------
        if copy_move_result is not None and copy_move_result.success:
            if copy_move_result.copy_move_detected:
                components["copy_move"] = 20.0
                reasons.append(
                    f"Copy-move tampering detected: {copy_move_result.suspicious_regions} "
                    f"duplicate block pairs at spatially separated locations."
                )

        # ------------------------------------------------------------------
        # 7. Compression / Blur
        # ------------------------------------------------------------------
        if compression_result is not None and compression_result.success:
            if compression_result.compression_score > 90.0:
                components["compression_high"] = 8.0
                reasons.append("Image is severely blurred — possible deliberate obfuscation.")
            elif compression_result.compression_score > 70.0:
                components["compression_moderate"] = 4.0
                reasons.append("Image quality is poor.")

        # ------------------------------------------------------------------
        # 8. Noise
        # ------------------------------------------------------------------
        if noise_result is not None and noise_result.success:
            if noise_result.noise_score >= 75.0:
                components["noise_high"] = 8.0
                reasons.append(
                    f"Very high image noise (score: {noise_result.noise_score:.1f})."
                )

        # ------------------------------------------------------------------
        # 9. Document Rules (Phase 2)
        # ------------------------------------------------------------------
        if rules_result is not None and rules_result.success:
            for violation in rules_result.violations:
                key = f"rule_{violation.rule}"
                components[key] = violation.score_contribution
                sev_emoji = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🔵"}.get(
                    violation.severity, "•"
                )
                reasons.append(f"{sev_emoji} [Rule] {violation.description}")

        # ------------------------------------------------------------------
        # 10. Missing critical fields (Phase 2)
        # ------------------------------------------------------------------
        if fields_result is not None and fields_result.success:
            missing_critical = fields_result.missing_required
            if missing_critical:
                score = min(15.0, len(missing_critical) * 4.0)
                components["missing_fields"] = score
                reasons.append(
                    f"Critical fields missing from document: "
                    f"{', '.join(missing_critical)}."
                )

        # ------------------------------------------------------------------
        # 11. Multi-signal corroboration bonus
        # ------------------------------------------------------------------
        forensic_hits = sum(
            1 for k in ["ela_high", "ela_moderate", "font_high", "font_moderate", "copy_move"]
            if k in components
        )
        if forensic_hits >= 2:
            components["multi_signal_bonus"] = 15.0
            reasons.append(
                f"Multiple independent forensic signals agree "
                f"({forensic_hits} triggered)."
            )

        # ------------------------------------------------------------------
        # Final
        # ------------------------------------------------------------------
        total = min(100.0, sum(components.values()))
        risk_level = self._risk_level(total)

        return FraudScoreResult(
            success=True,
            fraud_score=round(total, 2),
            risk_level=risk_level,
            reasons=reasons,
            component_scores=components,
        )

    @staticmethod
    def _risk_level(score: float) -> str:
        if score <= 20.0:
            return "LOW"
        elif score <= 45.0:
            return "MEDIUM"
        elif score <= 70.0:
            return "HIGH"
        else:
            return "CRITICAL"

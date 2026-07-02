"""
modules/analysis_pipeline.py

Unified document analysis pipeline — single source of truth for the
complete forensic flow:

    Upload → Validation → OCR → Document Classification → Metadata
    → Field Extraction → Document Rules → ELA → Font Analysis
    → Copy-Move Detection → Compression Analysis → Noise Analysis
    → AI Prediction → Fraud Scoring → Database Persistence

WHY THIS FILE EXISTS (Phase 4):
  Previously this exact sequence was duplicated inline inside
  pages/3_Analysis.py. That duplication meant any pipeline change had to
  be made in a Streamlit page, making it untestable outside the UI and
  risking the page and any future automation (training, batch processing,
  an eventual API) drifting out of sync.

  This module is now the ONLY place the pipeline sequence is defined.
  pages/3_Analysis.py becomes a thin UI layer that calls
  AnalysisPipeline.run() and renders the AnalysisResult it returns.

ERROR HANDLING (Phase 4):
  Every stage is individually wrapped. A failure in one stage (e.g.
  Tesseract crashing on a malformed PDF) is logged with full context and
  produces a degraded-but-present result object for that stage, rather
  than aborting the entire analysis. This mirrors how a bank officer
  would actually want the tool to behave — partial forensic information
  is still useful; a blank error screen is not.
"""

from __future__ import annotations

import logging
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from modules.upload_handler import UploadResult
from modules.file_validator import FileValidator, ValidationResult
from modules.metadata import MetadataExtractor, MetadataResult
from modules.ocr import OCRExtractor, OCRResult
from modules.document_classifier import DocumentClassifier, DocumentClassifierResult
from modules.field_extractor import FieldExtractor, FieldExtractionResult
from modules.document_rules import DocumentRulesEngine, DocumentRulesResult
from modules.adhar_parser import AadhaarParser, AadhaarParseResult
from modules.ela import ELAExtractor, ELAResult
from modules.font_analysis import FontAnalyzer, FontAnalysisResult
from modules.copy_move import CopyMoveDetector, CopyMoveResult
from modules.compression import CompressionAnalyzer, CompressionResult
from modules.noise import NoiseAnalyzer, NoiseResult
from modules.image_quality import ImageQualityAnalyzer, ImageQualityResult
from modules.pdf_analyzer import PDFAnalyzer, PDFAnalysisResult
from modules.predictor import Predictor, PredictionResult
from modules.fraud_scorer import FraudScorer, FraudScoreResult

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
PDF_EXTENSION = ".pdf"


# ===========================================================================
# Result container
# ===========================================================================

@dataclass
class StageError:
    stage: str
    message: str


@dataclass
class AnalysisResult:
    """
    Complete output of the analysis pipeline. Every field is Optional
    because a stage may legitimately not run (e.g. ELA does not run for
    PDFs — pdf_result is used instead) or may fail (in which case the
    field is None and a StageError is recorded in `errors`).
    """
    upload_result: UploadResult

    validation: Optional[ValidationResult] = None
    metadata: Optional[MetadataResult] = None
    ocr: Optional[OCRResult] = None
    classifier: Optional[DocumentClassifierResult] = None
    fields: Optional[FieldExtractionResult] = None
    aadhaar: Optional[AadhaarParseResult] = None
    rules: Optional[DocumentRulesResult] = None

    ela: Optional[ELAResult] = None
    font: Optional[FontAnalysisResult] = None
    copy_move: Optional[CopyMoveResult] = None
    compression: Optional[CompressionResult] = None
    noise: Optional[NoiseResult] = None
    image_quality: Optional[ImageQualityResult] = None
    pdf: Optional[PDFAnalysisResult] = None

    prediction: Optional[PredictionResult] = None
    fraud: Optional[FraudScoreResult] = None

    document_type: str = "UNKNOWN"
    db_analysis_id: Optional[int] = None

    errors: list = field(default_factory=list)   # list[StageError]

    @property
    def is_pdf(self) -> bool:
        return self.upload_result.file_extension.lower() == PDF_EXTENSION

    @property
    def is_image(self) -> bool:
        return self.upload_result.file_extension.lower() in IMAGE_EXTENSIONS

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0


ProgressCallback = Callable[[int, str], None]


# ===========================================================================
# Pipeline orchestrator
# ===========================================================================

class AnalysisPipeline:
    """
    Runs the complete forensic analysis pipeline for a single document.

    Usage:
        pipeline = AnalysisPipeline()   # or pass pre-built module instances
        result = pipeline.run(upload_result, progress_callback=my_callback)

    All sub-modules are constructed once and reused across run() calls —
    callers (e.g. Streamlit pages) should hold one AnalysisPipeline
    instance per process (wrapped in st.cache_resource) rather than
    constructing a new one per document.
    """

    def __init__(self) -> None:
        self.validator       = FileValidator()
        self.metadata_ext    = MetadataExtractor()
        self.ocr_ext         = OCRExtractor()
        self.classifier      = DocumentClassifier()
        self.field_extractor = FieldExtractor()
        self.rules_engine    = DocumentRulesEngine()
        self.aadhaar_parser  = AadhaarParser()
        self.ela_ext         = ELAExtractor()
        self.font_analyzer   = FontAnalyzer()
        self.copy_move_det   = CopyMoveDetector()
        self.compression_an  = CompressionAnalyzer()
        self.noise_an        = NoiseAnalyzer()
        self.image_quality   = ImageQualityAnalyzer()
        self.pdf_analyzer    = PDFAnalyzer()
        self.predictor       = Predictor()
        self.fraud_scorer    = FraudScorer()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(
        self,
        upload_result: UploadResult,
        progress_callback: Optional[ProgressCallback] = None,
        persist_to_db: bool = True,
    ) -> AnalysisResult:
        """
        Execute the full pipeline against a single uploaded document.

        Args:
            upload_result: The document to analyse.
            progress_callback: Optional fn(percent, label) for UI progress.
            persist_to_db: If True, saves the result to the SQLite audit DB
                           (database.db.save_analysis). Set False for
                           training/batch contexts that manage their own
                           persistence.

        Returns:
            AnalysisResult with every stage's output (or None + StageError
            for stages that failed).
        """
        result = AnalysisResult(upload_result=upload_result)
        ext = upload_result.file_extension.lower()
        is_image = ext in IMAGE_EXTENSIONS
        is_pdf = ext == PDF_EXTENSION

        def _progress(pct: int, label: str):
            if progress_callback:
                try:
                    progress_callback(pct, label)
                except Exception:
                    pass  # UI callback failures must never break analysis

        # -------------------- 1. Validation --------------------
        result.validation = self._safe_run(
            result, "validation", _progress, 5, "Validating file structure…",
            lambda: self.validator.validate(upload_result),
        )

        # -------------------- 2. Metadata --------------------
        result.metadata = self._safe_run(
            result, "metadata", _progress, 12, "Extracting metadata…",
            lambda: self.metadata_ext.extract(upload_result),
        )

        # -------------------- 3. OCR --------------------
        result.ocr = self._safe_run(
            result, "ocr", _progress, 25, "Running OCR text extraction…",
            lambda: self.ocr_ext.extract(upload_result),
        )

        # -------------------- 4. Document Classification --------------------
        result.classifier = self._safe_run(
            result, "classifier", _progress, 33, "Classifying document type…",
            lambda: self.classifier.classify(result.ocr) if result.ocr else None,
        )
        result.document_type = (
            result.classifier.document_type
            if result.classifier and result.classifier.success
            else "UNKNOWN"
        )

        # -------------------- 5. Field Extraction --------------------
        def _extract_fields():
            if result.ocr and result.ocr.success and result.document_type != "UNKNOWN":
                return self.field_extractor.extract(result.document_type, result.ocr.extracted_text)
            return None

        result.fields = self._safe_run(
            result, "fields", _progress, 40,
            f"Extracting fields for {result.document_type}…",
            _extract_fields,
        )

        # -------------------- 5b. Aadhaar-specific parsing --------------------
        def _parse_aadhaar():
            if result.document_type == "AADHAAR" and result.ocr and result.ocr.success:
                return self.aadhaar_parser.parse(result.ocr.extracted_text)
            return None

        result.aadhaar = self._safe_run(
            result, "aadhaar", _progress, 44,
            "Validating Aadhaar number…" if result.document_type == "AADHAAR" else "Preparing forensics…",
            _parse_aadhaar,
        )

        # -------------------- 6. Document Rules --------------------
        def _apply_rules():
            if result.fields and result.fields.success and result.document_type != "UNKNOWN":
                return self.rules_engine.validate(result.document_type, result.fields.fields)
            return None

        result.rules = self._safe_run(
            result, "rules", _progress, 48, "Applying document rules…",
            _apply_rules,
        )

        # -------------------- 7-11. Image forensics OR PDF aggregate --------------------
        if is_pdf:
            result.pdf = self._safe_run(
                result, "pdf", _progress, 65,
                "Analysing PDF pages (ELA, font, copy-move, compression, noise)…",
                lambda: self.pdf_analyzer.analyze(upload_result),
            )
        elif is_image:
            result.ela = self._safe_run(
                result, "ela", _progress, 52, "Running Error Level Analysis…",
                lambda: self.ela_ext.extract(upload_result),
            )
            result.font = self._safe_run(
                result, "font", _progress, 60, "Analysing font consistency…",
                lambda: self.font_analyzer.analyze(upload_result),
            )
            result.copy_move = self._safe_run(
                result, "copy_move", _progress, 68, "Running copy-move detection…",
                lambda: self.copy_move_det.detect(upload_result),
            )
            result.compression = self._safe_run(
                result, "compression", _progress, 74, "Analysing compression artefacts…",
                lambda: self.compression_an.analyze(upload_result),
            )
            result.noise = self._safe_run(
                result, "noise", _progress, 79, "Analysing noise levels…",
                lambda: self.noise_an.analyze(upload_result),
            )
            result.image_quality = self._safe_run(
                result, "image_quality", _progress, 83, "Assessing image quality…",
                lambda: self.image_quality.analyze(upload_result),
            )
        else:
            logger.info(
                "File extension '%s' supports no image/PDF forensics — "
                "only validation/metadata/OCR/rules apply.", ext,
            )

        # -------------------- 12. Fraud Scoring --------------------
        result.fraud = self._safe_run(
            result, "fraud", _progress, 90, "Computing fraud score…",
            lambda: self._compute_fraud_score(result),
        )
        if result.fraud is None:
            # Fraud scoring is mandatory — never leave it None for the UI.
            # Build a minimal failure-safe result so downstream code (UI,
            # report generator, DB writer) never has to null-check this.
            result.fraud = FraudScoreResult(
                success=False,
                fraud_score=0.0,
                risk_level="UNKNOWN",
                reasons=["Fraud scoring failed — see errors for details."],
            )

        # -------------------- 13. AI Prediction --------------------
        result.prediction = self._safe_run(
            result, "prediction", _progress, 95, "Running AI model prediction…",
            lambda: self.predictor.predict_from_results(
                validation_result=result.validation,
                ocr_result=result.ocr,
                ela_result=result.ela,
                font_result=result.font,
                noise_result=result.noise,
                compression_result=result.compression,
                copy_move_result=result.copy_move,
                rules_result=result.rules,
            ),
        )

        # -------------------- 14. Persistence --------------------
        if persist_to_db:
            _progress(98, "Saving to database…")
            result.db_analysis_id = self._safe_persist(result)

        _progress(100, "Analysis complete ✓")
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_fraud_score(self, result: AnalysisResult) -> FraudScoreResult:
        """
        Builds the correct argument set for FraudScorer depending on
        whether this is a PDF (uses worst-page aggregate signals built
        from PDFAnalysisResult) or an image (uses direct module results).
        """
        if result.is_pdf and result.pdf and result.pdf.success:
            pdf_r = result.pdf
            synthetic_ela = ELAResult(success=True, ela_score=pdf_r.worst_ela_score)
            synthetic_cm = CopyMoveResult(
                success=True,
                suspicious_regions=int(pdf_r.worst_copy_move_score),
                copy_move_detected=pdf_r.copy_move_detected_any_page,
            )
            synthetic_comp = CompressionResult(
                success=True, compression_score=pdf_r.worst_compression_score
            )
            synthetic_noise = NoiseResult(success=True, noise_score=pdf_r.worst_noise_score)
            synthetic_font = FontAnalysisResult(
                success=True,
                suspicious_count=int(pdf_r.worst_font_score),
                total_text_regions=max(1, int(pdf_r.worst_font_score) + 1),
            )
            return self.fraud_scorer.score(
                result.validation, result.metadata, result.ocr,
                ela_result=synthetic_ela,
                font_result=synthetic_font,
                copy_move_result=synthetic_cm,
                compression_result=synthetic_comp,
                noise_result=synthetic_noise,
                document_type=result.document_type,
                rules_result=result.rules,
                fields_result=result.fields,
            )

        return self.fraud_scorer.score(
            result.validation, result.metadata, result.ocr,
            ela_result=result.ela,
            font_result=result.font,
            copy_move_result=result.copy_move,
            compression_result=result.compression,
            noise_result=result.noise,
            document_type=result.document_type,
            rules_result=result.rules,
            fields_result=result.fields,
        )

    def _safe_persist(self, result: AnalysisResult) -> Optional[int]:
        """Persist to DB; failures here must never abort the analysis."""
        try:
            from database.db import save_analysis
            return save_analysis(
                upload_result=result.upload_result,
                fraud_result=result.fraud,
                classifier_result=result.classifier,
                ocr_result=result.ocr,
                validation_result=result.validation,
                metadata_result=result.metadata,
                ela_result=result.ela,
                font_result=result.font,
                copy_move_result=result.copy_move,
                noise_result=result.noise,
                compression_result=result.compression,
                pdf_result=result.pdf,
                prediction_result=result.prediction,
                rules_result=result.rules,
            )
        except Exception as exc:
            logger.warning("DB persistence failed (non-fatal): %s", exc)
            result.errors.append(StageError(stage="persistence", message=str(exc)))
            return None

    @staticmethod
    def _safe_run(
        result: AnalysisResult,
        stage_name: str,
        progress_fn: ProgressCallback,
        pct: int,
        label: str,
        fn: Callable[[], Any],
    ) -> Any:
        """
        Executes a single pipeline stage with progress reporting and
        structured error capture. On failure, logs the full traceback,
        appends a StageError to result.errors, and returns None so the
        pipeline can continue to the next stage.
        """
        progress_fn(pct, label)
        try:
            return fn()
        except Exception as exc:
            tb = traceback.format_exc()
            logger.error(
                "Pipeline stage '%s' failed for %s: %s\n%s",
                stage_name, result.upload_result.original_filename, exc, tb,
            )
            result.errors.append(StageError(stage=stage_name, message=str(exc)))
            return None

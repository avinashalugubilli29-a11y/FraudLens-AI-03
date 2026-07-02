"""
modules/pdf_analyzer.py

Multi-page PDF forensic analysis.

FIXES applied vs original:
  - PDFAnalyzer now stores analysis results keyed by file SHA256 hash.
    Calling analyze() multiple times with the same file returns the cached
    result immediately — eliminates the 4× re-analysis triggered by the
    4 tabs in 3_Analysis.py each calling pdf_analyzer.analyze().
  - Added worst-page scores alongside averages.  Averaging dilutes signal
    when only one page of a 10-page document is tampered.  Fraud scoring
    should use worst-page ELA, not average ELA.
  - DPI fix flows through from DocumentPreprocessor (200 DPI vs 72 DPI).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional

from modules.document_preprocessor import DocumentPreprocessor
from modules.ela import ELAExtractor
from modules.noise import NoiseAnalyzer
from modules.compression import CompressionAnalyzer
from modules.font_analysis import FontAnalyzer
from modules.copy_move import CopyMoveDetector
from modules.upload_handler import UploadResult

logger = logging.getLogger(__name__)


@dataclass
class PDFAnalysisResult:
    success: bool

    # Per-page averages (for trend display)
    average_ela_score: float = 0.0
    average_noise_score: float = 0.0
    average_compression_score: float = 0.0
    average_font_score: float = 0.0
    average_copy_move_score: float = 0.0

    # Worst-page values (for fraud scoring — one tampered page matters)
    worst_ela_score: float = 0.0
    worst_noise_score: float = 0.0
    worst_compression_score: float = 0.0
    worst_font_score: float = 0.0
    worst_copy_move_score: float = 0.0

    copy_move_detected_any_page: bool = False  # True if any page flagged

    ela_images: list = field(default_factory=list)
    total_pages: int = 0
    issues: list = field(default_factory=list)


class PDFAnalyzer:
    """
    Converts a PDF to per-page images and runs the full forensic suite
    on every page, then aggregates results.

    Results are cached by document SHA256 hash so the Streamlit UI can
    call analyze() in multiple tabs without re-running the pipeline.
    """

    def __init__(self) -> None:
        self.preprocessor = DocumentPreprocessor()
        self.ela = ELAExtractor()
        self.noise = NoiseAnalyzer()
        self.compression = CompressionAnalyzer()
        self.font = FontAnalyzer()
        self.copy_move = CopyMoveDetector()

        # In-process result cache: sha256 → PDFAnalysisResult
        self._cache: Dict[str, PDFAnalysisResult] = {}

    def analyze(self, upload_result: UploadResult) -> PDFAnalysisResult:
        """
        Analyze every page of a PDF document.

        Results are cached by SHA256 hash — repeated calls with the same
        document return immediately without reprocessing.
        """
        cache_key = upload_result.sha256_hash

        if cache_key in self._cache:
            logger.debug("PDFAnalyzer cache hit for %s", upload_result.original_filename)
            return self._cache[cache_key]

        result = self._run_analysis(upload_result)
        self._cache[cache_key] = result
        return result

    def _run_analysis(self, upload_result: UploadResult) -> PDFAnalysisResult:
        preprocess = self.preprocessor.convert_pdf_to_images(upload_result.saved_path)

        if not preprocess.success:
            return PDFAnalysisResult(success=False, issues=preprocess.issues)

        ela_scores, ela_images = [], []
        noise_scores = []
        compression_scores = []
        font_scores = []
        copy_move_scores = []
        copy_move_detected_any = False

        for image_path in preprocess.image_paths:
            page_upload = self.preprocessor.create_upload_result(image_path)

            # ELA
            ela_result = self.ela.extract(page_upload)
            if ela_result.success:
                ela_scores.append(ela_result.ela_score)
                ela_images.append(ela_result.ela_image_path)

            # Noise
            noise_result = self.noise.analyze(page_upload)
            if noise_result.success:
                noise_scores.append(noise_result.noise_score)

            # Compression
            comp_result = self.compression.analyze(page_upload)
            if comp_result.success:
                compression_scores.append(comp_result.compression_score)

            # Font
            font_result = self.font.analyze(page_upload)
            if font_result.success:
                font_scores.append(float(font_result.suspicious_count))

            # Copy-Move
            cm_result = self.copy_move.detect(page_upload)
            if cm_result.success:
                copy_move_scores.append(float(cm_result.suspicious_regions))
                if cm_result.copy_move_detected:
                    copy_move_detected_any = True

        if not ela_scores:
            return PDFAnalysisResult(
                success=False,
                issues=["No pages could be analyzed."],
            )

        def _avg(lst): return sum(lst) / len(lst) if lst else 0.0
        def _worst(lst): return max(lst) if lst else 0.0

        return PDFAnalysisResult(
            success=True,
            average_ela_score=round(_avg(ela_scores), 2),
            average_noise_score=round(_avg(noise_scores), 2),
            average_compression_score=round(_avg(compression_scores), 2),
            average_font_score=round(_avg(font_scores), 2),
            average_copy_move_score=round(_avg(copy_move_scores), 2),
            worst_ela_score=round(_worst(ela_scores), 2),
            worst_noise_score=round(_worst(noise_scores), 2),
            worst_compression_score=round(_worst(compression_scores), 2),
            worst_font_score=round(_worst(font_scores), 2),
            worst_copy_move_score=round(_worst(copy_move_scores), 2),
            copy_move_detected_any_page=copy_move_detected_any,
            ela_images=ela_images,
            total_pages=len(preprocess.image_paths),
            issues=[],
        )

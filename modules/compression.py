"""
modules/compression.py

Compression / blur analysis for banking document forensics.

Phase 6 calibration — root cause: "heavily blurred" on every clean PDF.

PROBLEM:
  Original formula: score = max(0, min(100, (1000 - variance) / 10))

  When variance >= 1000 the formula produces:
    (1000 - 1000) / 10 = 0  → score = 0  (treated as NOT blurry)
    (1000 - 5000) / 10 = -400 → max(0, -400) = 0

  So for rasterised PDF pages (variance 3000-10000+), the formula
  actually returns 0 — NOT blurry — which is correct!

  BUT: when the PDF pages are very clean with moderate sharpness
  (variance ~200-800, common for pages with lots of white space and
  only a moderate amount of text), the formula returns:
    (1000 - 300) / 10 = 70 → "moderately blurry" warning

  This fires on NORMAL salary slip pages that have a lot of white
  space. The 1000 baseline was chosen for photographic documents where
  a sharp photo has variance 500-2000; a PDF page with moderate
  text density reads as "blurry" under this same baseline.

ADDITIONAL PROBLEM:
  The field is named "compression_score" but the formula measures BLUR
  (inverse of Laplacian variance), not JPEG compression artefacts.
  fraud_scorer.py interprets high score as "heavy blur" since Phase 6.
  The naming stays for backward compatibility but the docstring and
  threshold are fixed.

FIXES APPLIED:
  1. Same source-type detection as noise.py (filename prefix + variance
     + brightness heuristic) so PDF pages use a PDF-appropriate baseline.
  2. For rasterised PDF pages:
       variance < 150  → severely degraded (score 80-100)
       150-600         → below-normal sharpness (score 20-60)
       600+            → normal or sharp (score 0)
  3. For photographic documents: formula retained but baseline changed
     from 1000 → 600 to match the empirical sharp-photo range:
       variance < 50   → very blurry (score ~90)
       50-300          → blurry (score 30-90)
       300-600         → below average (score 0-30)
       600+            → normal/sharp (score 0)
  4. "Blank/near-blank page" shortcut retained (variance < 2 → score 0).
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import List

import cv2
import numpy as np

from modules.upload_handler import UploadResult

logger = logging.getLogger(__name__)

# Filename prefix for PDF-derived pages (from document_preprocessor.py)
PDF_PAGE_PREFIX = "page_"

# Thresholds for RASTERISED PDF pages
PDF_SEVERE    = 150.0    # Below → severely degraded
PDF_LOW       = 600.0    # Below (but above SEVERE) → below-normal sharpness

# Thresholds for PHOTOGRAPHIC documents
PHOTO_SEVERE  = 50.0     # Below → very blurry
PHOTO_LOW     = 300.0    # Below (but above SEVERE) → blurry
PHOTO_NORMAL  = 600.0    # Above → normal (score 0)


@dataclass
class CompressionResult:
    success: bool
    compression_score: float = 0.0   # 0 = normal, 100 = severely blurred/degraded
    raw_variance: float = 0.0
    source_type: str = "unknown"
    issues: List[str] = field(default_factory=list)


class CompressionAnalyzer:
    """
    Measures document image sharpness via Laplacian variance and maps it
    to a blur/degradation score, with domain-appropriate normalisation
    for rasterised PDF pages vs. photographic documents.

    compression_score semantics:
      0–20  : Normal sharpness — no concern
      20–50 : Below average — worth noting but not conclusive
      50–80 : Poor quality — may indicate deliberate obfuscation
      80–100: Severe degradation — strong anomaly signal
    """

    def analyze(self, upload_result: UploadResult) -> CompressionResult:
        ext = upload_result.file_extension.lower()
        if ext not in [".jpg", ".jpeg", ".png"]:
            return CompressionResult(
                success=False,
                issues=["Compression analysis supports images only (JPG/PNG)."],
            )

        image = cv2.imread(upload_result.saved_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return CompressionResult(
                success=False,
                issues=["Failed to load image for compression analysis."],
            )

        variance = float(cv2.Laplacian(image, cv2.CV_64F).var())

        # Blank / near-blank page — not a quality issue, score 0
        if variance < 2.0:
            return CompressionResult(
                success=True,
                compression_score=0.0,
                raw_variance=round(variance, 2),
                source_type="blank",
                issues=["Blank or near-blank image page."],
            )

        source_type = self._detect_source_type(upload_result, image, variance)

        if source_type == "pdf_page":
            return self._score_pdf(variance)
        else:
            return self._score_photo(variance)

    # ── Source-type detection ─────────────────────────────────────────────────

    @staticmethod
    def _detect_source_type(
        upload_result: UploadResult,
        gray: np.ndarray,
        variance: float,
    ) -> str:
        fname = os.path.basename(upload_result.saved_filename or "")
        if fname.startswith(PDF_PAGE_PREFIX):
            return "pdf_page"
        # Secondary: high variance + bright background → rasterised PDF
        if variance > 4000 and float(np.mean(gray)) > 180:
            return "pdf_page"
        return "photo"

    # ── Scoring ───────────────────────────────────────────────────────────────

    @staticmethod
    def _score_pdf(variance: float) -> CompressionResult:
        issues: List[str] = []

        if variance < PDF_SEVERE:
            score = round(
                80.0 + 20.0 * (1.0 - variance / PDF_SEVERE), 2
            )
            score = min(100.0, score)
            issues.append(
                f"PDF page severely lacking in sharpness (variance: {variance:.0f}) "
                f"— document may have been re-rasterised after editing."
            )
        elif variance < PDF_LOW:
            # Map [PDF_SEVERE, PDF_LOW] → [20, 60]
            score = round(
                20.0 + 40.0 * (1.0 - (variance - PDF_SEVERE) / (PDF_LOW - PDF_SEVERE)), 2
            )
            issues.append(
                f"PDF page sharpness is below normal (variance: {variance:.0f})."
            )
        else:
            score = 0.0   # Normal crisp PDF — no anomaly

        return CompressionResult(
            success=True,
            compression_score=score,
            raw_variance=round(variance, 2),
            source_type="pdf_page",
            issues=issues,
        )

    @staticmethod
    def _score_photo(variance: float) -> CompressionResult:
        issues: List[str] = []

        if variance < PHOTO_SEVERE:
            # Map [0, PHOTO_SEVERE] → [60, 100]
            score = round(
                60.0 + 40.0 * (1.0 - variance / PHOTO_SEVERE), 2
            )
            score = min(100.0, score)
            issues.append(
                f"Image is very blurry (sharpness variance: {variance:.0f}) — "
                f"document content may be deliberately obscured."
            )
        elif variance < PHOTO_LOW:
            # Map [PHOTO_SEVERE, PHOTO_LOW] → [30, 60]
            score = round(
                30.0 + 30.0 * (1.0 - (variance - PHOTO_SEVERE) / (PHOTO_LOW - PHOTO_SEVERE)), 2
            )
            issues.append(
                f"Image is blurry (sharpness variance: {variance:.0f}) — "
                f"may affect document readability."
            )
        elif variance < PHOTO_NORMAL:
            # Map [PHOTO_LOW, PHOTO_NORMAL] → [0, 30]
            score = round(
                30.0 * (1.0 - (variance - PHOTO_LOW) / (PHOTO_NORMAL - PHOTO_LOW)), 2
            )
        else:
            score = 0.0   # Normal or sharp photo — no anomaly

        return CompressionResult(
            success=True,
            compression_score=score,
            raw_variance=round(variance, 2),
            source_type="photo",
            issues=issues,
        )

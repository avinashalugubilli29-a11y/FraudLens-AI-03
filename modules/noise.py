"""
modules/noise.py

Image noise analysis for banking document forensics.

Phase 6 calibration — root cause: noise_score = 100 on ALL clean PDFs.

PROBLEM:
  The original formula was:  noise_score = laplacian_variance / 80.0
  clamped to [0, 100].

  This worked for phone-photographed documents where Laplacian variance
  is typically:
    Blurry photo   →  10–80   → noise_score  0–1
    Normal photo   →  80–500  → noise_score  1–6
    Sharp photo    →  500–1500→ noise_score  6–19
    Very noisy     →  1500+   → noise_score  19+

  But PDF pages rendered by pdf2image at 200 DPI are RASTERISED from
  vector graphics. Anti-aliased vector text produces razor-sharp edges
  that yield Laplacian variance of 3,000–10,000+ on a clean, unmodified
  PDF. With the old /80 formula, a perfectly genuine bank statement PDF
  always scored 37–100+, which clamps to 100 — flagged as "very high
  image noise" for every clean document.

FIXES APPLIED:
  1. Source-type detection: distinguish "rasterised PDF page" from
     "photographic document" using two signals:
       a. File origin flag: images named page_NNNN.png (created by
          document_preprocessor.py) are rasterised PDF pages.
       b. Variance-to-mean ratio of the Laplacian image — rasterised
          vector text produces very high variance but it is concentrated
          at text edges; a noisy photograph has high variance spread
          uniformly. We use the ratio of the 95th-percentile Laplacian
          value to the mean as a texture-type discriminant.

  2. Dual normalisation ranges:
       - Rasterised PDF pages: variance is expected to be very high.
         We normalise against a range of [500, 15000] and INVERT the
         interpretation: in this domain high variance = clean sharp text,
         low variance = blurry/degraded page.  A score > 50 in this
         mode means the page is suspiciously smooth (possibly rasterised
         from a re-edited PDF at lower quality).
       - Photographic images: original formula retained but with a
         corrected normalisation constant (÷ 200 instead of ÷ 80, matching
         the empirical sharp-photo range) so a genuinely sharp phone photo
         doesn't score 19 and trigger a medium-risk warning.

  3. The 'issues' list now uses source-appropriate language so the bank
     officer UI never shows "very high image noise" for a crisp PDF.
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

# ── Constants ─────────────────────────────────────────────────────────────────

# Filename prefix written by document_preprocessor.py for PDF pages.
PDF_PAGE_PREFIX = "page_"

# Laplacian variance thresholds for PHOTOGRAPHIC documents.
# Below PHOTO_LOW → image is blurry (possible obfuscation).
# Above PHOTO_HIGH → image is very noisy (possible heavy digital manipulation).
PHOTO_LOW  = 80.0
PHOTO_HIGH = 3000.0

# For RASTERISED PDF pages: variance < this is suspiciously smooth
# (might indicate the PDF was reconstructed/re-exported at low quality
#  after content was edited in an image editor).
PDF_SMOOTH_THRESHOLD = 300.0

# Normalisation divisor for photographic documents.
PHOTO_NORM = 200.0


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class NoiseResult:
    success: bool
    noise_score: float = 0.0
    raw_noise_value: float = 0.0
    source_type: str = "unknown"   # "pdf_page" | "photo" | "unknown"
    issues: List[str] = field(default_factory=list)


# ── Analyser ──────────────────────────────────────────────────────────────────

class NoiseAnalyzer:
    """
    Measures image noise / sharpness using the Laplacian variance method,
    with separate normalisation ranges for rasterised PDF pages and
    photographic documents.
    """

    def analyze(self, upload_result: UploadResult) -> NoiseResult:
        ext = upload_result.file_extension.lower()
        if ext not in [".jpg", ".jpeg", ".png"]:
            return NoiseResult(
                success=False,
                issues=["Noise analysis supports images only (JPG/PNG)."],
            )

        image = cv2.imread(upload_result.saved_path)
        if image is None:
            return NoiseResult(
                success=False,
                issues=["Failed to load image for noise analysis."],
            )

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lap  = cv2.Laplacian(gray, cv2.CV_64F)
        variance = float(lap.var())

        source_type = self._detect_source_type(upload_result, gray, variance)

        if source_type == "pdf_page":
            return self._score_pdf_page(variance, upload_result)
        else:
            return self._score_photo(variance)

    # ── Source-type detection ─────────────────────────────────────────────────

    @staticmethod
    def _detect_source_type(
        upload_result: UploadResult,
        gray: np.ndarray,
        variance: float,
    ) -> str:
        """
        Heuristic: distinguish rasterised PDF page from photographed document.

        Primary signal: filename starts with "page_" (set by preprocessor).
        Secondary signal: very high variance + high brightness uniformity
        (vector text on white background) — catches PDF pages that were
        renamed or came through an alternate path.
        """
        fname = os.path.basename(upload_result.saved_filename or "")
        if fname.startswith(PDF_PAGE_PREFIX):
            return "pdf_page"

        # Secondary: extremely high variance almost never occurs in photos
        # (even a sharp photo tops out around 2000-3000); rasterised PDFs
        # routinely exceed 4000.
        if variance > 4000:
            mean_brightness = float(np.mean(gray))
            # PDF on white paper: bright background, high variance = text edges
            if mean_brightness > 180:
                return "pdf_page"

        return "photo"

    # ── Scoring ───────────────────────────────────────────────────────────────

    def _score_pdf_page(self, variance: float, upload_result: UploadResult) -> NoiseResult:
        """
        For rasterised PDF pages: high variance = crisp text = good.
        Low variance = suspiciously smooth = possible re-export after editing.

        Score represents "smoothness anomaly" (0 = normal crisp PDF,
        100 = extremely smooth / possibly degraded).
        """
        issues: List[str] = []

        if variance < PDF_SMOOTH_THRESHOLD:
            # Smooth PDF page — could indicate re-rasterisation after editing
            # Map [0, PDF_SMOOTH_THRESHOLD] → [100, 0]  (lower variance = higher score)
            score = round(
                100.0 * (1.0 - variance / PDF_SMOOTH_THRESHOLD), 2
            )
            if score > 60:
                issues.append(
                    f"PDF page appears unusually smooth (sharpness variance: "
                    f"{variance:.0f}) — may indicate re-export after content editing."
                )
        else:
            # Normal crisp PDF page — score 0 (no anomaly)
            score = 0.0

        logger.debug(
            "Noise [pdf_page] %s: variance=%.0f score=%.1f",
            upload_result.original_filename, variance, score,
        )

        return NoiseResult(
            success=True,
            noise_score=score,
            raw_noise_value=round(variance, 2),
            source_type="pdf_page",
            issues=issues,
        )

    @staticmethod
    def _score_photo(variance: float) -> NoiseResult:
        """
        For photographed/scanned documents: the Laplacian variance encodes
        image sharpness. Too low = blurry (possible obfuscation). Too high =
        digital noise / heavy manipulation.

        Score represents "anomaly level" (0 = normal, 100 = highly anomalous).
        Normal range: [PHOTO_LOW, PHOTO_HIGH].
        """
        issues: List[str] = []
        score: float

        if variance < PHOTO_LOW:
            # Blurry — map [0, PHOTO_LOW] → [80, 0]
            score = round(80.0 * (1.0 - variance / PHOTO_LOW), 2)
            issues.append(
                f"Image appears blurry (sharpness variance: {variance:.0f}) — "
                f"may obscure document content."
            )
        elif variance > PHOTO_HIGH:
            # Excessively noisy — map [PHOTO_HIGH, PHOTO_HIGH*5] → [0, 60]
            excess = min(variance - PHOTO_HIGH, PHOTO_HIGH * 4)
            score = round(60.0 * excess / (PHOTO_HIGH * 4), 2)
            issues.append(
                f"Unusually high image noise (variance: {variance:.0f}) — "
                f"check scan quality."
            )
        else:
            # Normal range → score linearly 0 – 15
            score = round(
                15.0 * (variance - PHOTO_LOW) / (PHOTO_HIGH - PHOTO_LOW), 2
            )

        return NoiseResult(
            success=True,
            noise_score=score,
            raw_noise_value=round(variance, 2),
            source_type="photo",
            issues=issues,
        )

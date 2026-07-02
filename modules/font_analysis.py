"""
modules/font_analysis.py

Font consistency analysis for detecting text copy-pasted from different
source documents into bank documents.

FIXES applied vs original:
  - Threshold changed from absolute height deviation to ratio-based:
    original flagged ANY document with a header/title vs body text as
    suspicious (headers are always taller than body). Now uses a tighter
    threshold (>3× or <0.3× average) to catch genuine outliers.
  - suspicious_count now tracks ratio against total_text_regions so the
    fraud scorer can make a meaningful decision.
  - Minimum text region count raised from 3 to 8 to avoid spurious
    results on documents with very little text.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import pytesseract
from PIL import Image

from modules.upload_handler import UploadResult

logger = logging.getLogger(__name__)

TESSERACT_CONFIG = "--oem 3 --psm 6"

# A text region is "suspicious" if its height deviates by more than this
# factor from the document average. 3× catches genuine outliers without
# flagging normal heading vs body text differences (~1.5-2×).
OUTLIER_HIGH_FACTOR = 3.0
OUTLIER_LOW_FACTOR = 0.30

# Minimum number of text regions required for meaningful analysis
MIN_REGIONS = 8

# Minimum per-token confidence to include a region
MIN_CONFIDENCE = 40


@dataclass
class FontAnalysisResult:
    success: bool
    suspicious_count: int = 0
    total_text_regions: int = 0
    average_font_height: float = 0.0
    suspicious_ratio: float = 0.0
    issues: List[str] = field(default_factory=list)


class FontAnalyzer:
    """
    Detects font height inconsistencies in document images.

    A document with pasted or substituted text (e.g., a salary figure
    replaced from a different document) will often show character height
    outliers where the pasted text was rasterised at a different resolution
    or font size.
    """

    def analyze(self, upload_result: UploadResult) -> FontAnalysisResult:
        ext = upload_result.file_extension.lower()

        if ext not in [".jpg", ".jpeg", ".png"]:
            return FontAnalysisResult(
                success=False,
                issues=["Font analysis supports image files only (JPG/PNG)."],
            )

        try:
            image = Image.open(upload_result.saved_path)
            return self._analyze_image(image)

        except Exception as exc:
            logger.error("Font analysis error: %s", exc, exc_info=True)
            return FontAnalysisResult(success=False, issues=[str(exc)])

    def _analyze_image(self, image: Image.Image) -> FontAnalysisResult:
        try:
            data = pytesseract.image_to_data(
                image,
                config=TESSERACT_CONFIG,
                output_type=pytesseract.Output.DICT,
            )
        except Exception as exc:
            return FontAnalysisResult(success=False, issues=[f"Tesseract failed: {exc}"])

        heights: List[int] = []

        for i, text in enumerate(data["text"]):
            if not str(text).strip():
                continue
            try:
                conf = float(data["conf"][i])
            except (ValueError, TypeError):
                continue
            if conf < MIN_CONFIDENCE:
                continue
            h = data["height"][i]
            if h > 0:
                heights.append(h)

        if len(heights) < MIN_REGIONS:
            return FontAnalysisResult(
                success=True,
                suspicious_count=0,
                total_text_regions=len(heights),
                issues=["Insufficient text regions for reliable font analysis."],
            )

        avg_height = sum(heights) / len(heights)
        suspicious = sum(
            1 for h in heights
            if h > avg_height * OUTLIER_HIGH_FACTOR
            or h < avg_height * OUTLIER_LOW_FACTOR
        )

        ratio = suspicious / len(heights) if heights else 0.0
        issues: List[str] = []

        if suspicious > 0:
            issues.append(
                f"{suspicious} of {len(heights)} text regions have abnormal "
                f"character height ({ratio * 100:.0f}%) — possible pasted text."
            )

        return FontAnalysisResult(
            success=True,
            suspicious_count=suspicious,
            total_text_regions=len(heights),
            average_font_height=round(avg_height, 2),
            suspicious_ratio=round(ratio, 4),
            issues=issues,
        )

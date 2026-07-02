"""
modules/image_quality.py

Supplementary image-quality diagnostics shown in the UI alongside the
core forensic signals (ELA, font, copy-move, compression, noise).
Not currently consumed by FraudScorer/Predictor — this is informational
context for the reviewing officer (e.g. "this scan is too blurry/dark
to trust a low fraud score").

Reconstructed for the merged repository — referenced by
analysis_pipeline.py (ImageQualityAnalyzer.analyze).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List

import numpy as np
from PIL import Image

from modules.upload_handler import UploadResult

logger = logging.getLogger(__name__)


@dataclass
class ImageQualityResult:
    success: bool
    sharpness_score: float = 0.0       # 0-100, higher = sharper
    brightness: float = 0.0            # 0-255 mean pixel intensity
    contrast: float = 0.0              # 0-100, normalized std dev
    resolution: tuple = (0, 0)
    is_low_quality: bool = False
    issues: List[str] = field(default_factory=list)


class ImageQualityAnalyzer:
    """
    Computes blur, brightness, contrast, and resolution checks so a
    reviewer can tell a clean low-risk document from a low-quality scan
    that simply didn't trigger many forensic signals.
    """

    BLUR_THRESHOLD = 30.0       # below this, image is considered blurry
    MIN_RESOLUTION = (400, 400)

    def analyze(self, upload_result: UploadResult) -> ImageQualityResult:
        ext = upload_result.file_extension.lower()
        if ext not in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"]:
            return ImageQualityResult(
                success=False,
                issues=[f"Image quality analysis supports image formats only. Got: {ext}"],
            )

        try:
            image = Image.open(upload_result.saved_path).convert("L")
            gray = np.array(image, dtype=np.float64)
            h, w = gray.shape

            sharpness_raw = self._laplacian_variance(gray)
            sharpness_score = float(np.clip(sharpness_raw / 5.0, 0.0, 100.0))

            brightness = float(np.mean(gray))
            contrast = float(np.clip((np.std(gray) / 128.0) * 100.0, 0.0, 100.0))

            issues = []
            is_low_quality = False

            if sharpness_raw < self.BLUR_THRESHOLD:
                is_low_quality = True
                issues.append("Image appears blurry — sharpness below threshold.")
            if brightness < 40:
                is_low_quality = True
                issues.append("Image is very dark.")
            elif brightness > 235:
                is_low_quality = True
                issues.append("Image is overexposed / washed out.")
            if w < self.MIN_RESOLUTION[0] or h < self.MIN_RESOLUTION[1]:
                is_low_quality = True
                issues.append(
                    f"Resolution {w}x{h} is below recommended minimum "
                    f"{self.MIN_RESOLUTION[0]}x{self.MIN_RESOLUTION[1]}."
                )

            return ImageQualityResult(
                success=True,
                sharpness_score=round(sharpness_score, 2),
                brightness=round(brightness, 2),
                contrast=round(contrast, 2),
                resolution=(w, h),
                is_low_quality=is_low_quality,
                issues=issues,
            )

        except Exception as exc:
            logger.error("Image quality analysis failed: %s", exc, exc_info=True)
            return ImageQualityResult(success=False, issues=[str(exc)])

    @staticmethod
    def _laplacian_variance(gray: np.ndarray) -> float:
        """Variance of the Laplacian — a standard, cheap blur metric."""
        kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
        try:
            from scipy.signal import convolve2d
            lap = convolve2d(gray, kernel, mode="same", boundary="symm")
        except ImportError:
            padded = np.pad(gray, 1, mode="symmetric")
            lap = (
                padded[:-2, 1:-1] + padded[2:, 1:-1]
                + padded[1:-1, :-2] + padded[1:-1, 2:]
                - 4 * padded[1:-1, 1:-1]
            )
        return float(np.var(lap))

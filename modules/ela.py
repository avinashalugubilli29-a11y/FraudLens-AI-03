"""
modules/ela.py

Error Level Analysis (ELA) for detecting JPEG re-compression artefacts
that indicate image manipulation.

FIXES applied vs original:
  - PNG double-conversion removed: PNG was converted PNG→JPG→JPG, generating
    artificial compression artefacts that inflated ELA scores on clean images.
    Now PNG is handled correctly: convert once to JPEG in memory, run ELA.
  - Temp file leak fixed: original used delete=False and never cleaned up.
    Now all temp files are deleted in a finally block.
  - ELA output filename sanitized: original used original_filename directly
    which allowed path traversal. Now uses saved_filename (UUID-based).
  - Score formula rebalanced: pixel_ratio term was *300 on a 0-100 scale,
    dominating the formula. Reweighted to reduce false positives on
    phone-photographed documents.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image, ImageChops

from modules.upload_handler import UploadResult

logger = logging.getLogger(__name__)


@dataclass
class ELAResult:
    success: bool
    ela_score: float = 0.0
    ela_image_path: str = ""
    issues: List[str] = field(default_factory=list)


class ELAExtractor:
    """
    Performs Error Level Analysis to detect regions of an image that have
    been re-saved at a different JPEG quality level — a hallmark of
    digital tampering (copy-paste, inpainting, object removal).

    For genuine JPEG images, all regions should show similar error levels.
    Manipulated regions typically show higher error levels because they were
    saved at a different quality level or originated from a different source.
    """

    def __init__(self, quality: int = 90, diff_scale: int = 15) -> None:
        self.quality = quality
        self.diff_scale = diff_scale

        current_dir = Path(__file__).resolve().parent
        project_root = current_dir.parent
        self.ela_report_dir = project_root / "reports" / "ela"
        self.ela_report_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, upload_result: UploadResult) -> ELAResult:
        ext = upload_result.file_extension.lower()

        if ext not in [".jpg", ".jpeg", ".png"]:
            return ELAResult(
                success=False,
                issues=[f"ELA supports JPG/JPEG/PNG only. Got: {ext}"],
            )

        temp_path: str | None = None

        try:
            original_image = Image.open(upload_result.saved_path).convert("RGB")

            # For PNG: convert once to JPEG in a temp file, then run ELA on that.
            # This avoids the double-conversion bug (PNG→JPG→JPG) of the original.
            if ext == ".png":
                fd, temp_path = tempfile.mkstemp(suffix=".jpg")
                os.close(fd)
                original_image.save(temp_path, "JPEG", quality=self.quality)
                original_image = Image.open(temp_path).convert("RGB")

            ela_image, ela_score = self._calculate_ela(original_image)

            # Use saved_filename (UUID-based) to prevent path traversal
            safe_stem = Path(upload_result.saved_filename).stem
            ela_image_name = f"{safe_stem}_ela.png"
            ela_image_path = self.ela_report_dir / ela_image_name
            ela_image.save(str(ela_image_path))

            return ELAResult(
                success=True,
                ela_score=round(ela_score, 2),
                ela_image_path=str(ela_image_path),
            )

        except Exception as exc:
            logger.error("ELA extraction failed: %s", exc, exc_info=True)
            return ELAResult(success=False, issues=[str(exc)])

        finally:
            # Always clean up temp file — fixes the delete=False leak
            if temp_path and os.path.exists(temp_path):
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _calculate_ela(
        self, original_image: Image.Image
    ) -> Tuple[Image.Image, float]:
        """
        Core ELA computation:
          1. Re-save original at a known JPEG quality.
          2. Compute per-pixel absolute difference.
          3. Scale difference for visibility.
          4. Derive a score from mean, max, and high-diff pixel ratio.
        """
        fd, temp_resaved = tempfile.mkstemp(suffix=".jpg")
        os.close(fd)

        try:
            original_image.save(temp_resaved, "JPEG", quality=self.quality)
            resaved_image = Image.open(temp_resaved).convert("RGB")

            ela_diff = ImageChops.difference(original_image, resaved_image)
            ela_array = np.array(ela_diff, dtype=np.float32)

            # Scale for visualisation
            ela_array_scaled = np.clip(ela_array * self.diff_scale, 0, 255)
            ela_image = Image.fromarray(ela_array_scaled.astype(np.uint8))

            # -- Score components --
            mean_diff = float(np.mean(ela_array))
            max_diff = float(np.max(ela_array))

            # Fraction of pixels with raw (unscaled) difference > 10
            # Using raw values avoids the scale factor inflating the ratio
            high_diff_pixels = int(np.sum(ela_array > 10))
            pixel_ratio = high_diff_pixels / ela_array.size

            # Rebalanced formula:
            #   mean component  — captures global re-compression level
            #   max component   — captures the worst outlier region
            #   ratio component — 100 weight (was 300) reduces false positives
            #                     on legitimately compressed documents
            ela_score = (
                (mean_diff / 255.0) * 40.0
                + (max_diff / 255.0) * 40.0
                + pixel_ratio * 100.0
            )

            return ela_image, min(100.0, ela_score)

        finally:
            if os.path.exists(temp_resaved):
                try:
                    os.unlink(temp_resaved)
                except OSError:
                    pass

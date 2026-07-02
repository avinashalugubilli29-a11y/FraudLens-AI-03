"""
modules/ocr.py

OCR extraction using Tesseract with preprocessing pipeline optimised
for bank document photographs and scans.

FIXES applied vs original:
  - Added preprocessing pipeline: grayscale → denoise → adaptive threshold
    → deskew. Bank documents photographed on phones need this to achieve
    usable OCR confidence.
  - PDF DPI set to 200 (was default 72). At 72 DPI, small fonts in
    salary slips and bank statements are unreadable by Tesseract.
  - Confidence averaging fixed: original included 0-confidence tokens
    (spaces, punctuation) which dragged averages down on clean documents,
    producing false fraud signals. Now only tokens with conf >= 10 are
    included in the average.
  - Tesseract config added: --oem 3 --psm 6 works better for multi-column
    bank documents than the default single-page mode.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np
import pytesseract
from PIL import Image
from pdf2image import convert_from_path

from modules.upload_handler import UploadResult

logger = logging.getLogger(__name__)

# Tesseract configuration suited for bank documents
TESSERACT_CONFIG = "--oem 3 --psm 6"

# Minimum per-token confidence to include in the average (0-100 scale)
MIN_TOKEN_CONFIDENCE = 10

# DPI for PDF→image conversion — 200 is minimum for readable bank document OCR
PDF_DPI = 200


@dataclass
class OCRResult:
    success: bool
    extracted_text: str = ""
    text_length: int = 0
    confidence_score: float = 0.0
    word_count: int = 0
    issues: List[str] = field(default_factory=list)


class OCRExtractor:
    """
    Extracts text from bank documents (PDF and image formats) using
    Tesseract OCR with a preprocessing pipeline designed for scanned
    and photographed documents.
    """

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def extract(self, upload_result: UploadResult) -> OCRResult:
        file_path = upload_result.saved_path
        ext = upload_result.file_extension.lower()
        issues: List[str] = []

        try:
            if ext == ".pdf":
                return self._extract_from_pdf(file_path)

            elif ext in [".png", ".jpg", ".jpeg", ".tiff", ".bmp"]:
                with Image.open(file_path) as img:
                    text, confidence = self._ocr_image(img, file_path)

                if not text.strip():
                    return OCRResult(
                        success=False,
                        issues=["No text could be extracted from the image."],
                    )

                return OCRResult(
                    success=True,
                    extracted_text=text,
                    text_length=len(text),
                    confidence_score=round(confidence, 2),
                    word_count=len(text.split()),
                    issues=issues,
                )

            else:
                return OCRResult(
                    success=False,
                    issues=[f"Unsupported file type for OCR: {ext}"],
                )

        except Exception as exc:
            logger.error("OCR extraction error for %s: %s", file_path, exc, exc_info=True)
            return OCRResult(success=False, issues=[str(exc)])

    # ------------------------------------------------------------------
    # Internal — PDF handling
    # ------------------------------------------------------------------

    def _extract_from_pdf(self, file_path: str) -> OCRResult:
        """Convert PDF pages to images at 200 DPI, then OCR each page."""
        try:
            pages = convert_from_path(file_path, dpi=PDF_DPI)
        except Exception as exc:
            return OCRResult(
                success=False,
                issues=[f"PDF to image conversion failed: {exc}"],
            )

        all_text: List[str] = []
        all_confidences: List[float] = []

        for i, page_img in enumerate(pages):
            try:
                text, conf = self._ocr_image(page_img, f"{file_path}[page {i+1}]")
                if text.strip():
                    all_text.append(text)
                if conf > 0:
                    all_confidences.append(conf)
            except Exception as exc:
                logger.warning("OCR failed on page %d of %s: %s", i + 1, file_path, exc)

        if not all_text:
            return OCRResult(
                success=False,
                issues=["No readable text found in PDF."],
            )

        combined_text = "\n\n".join(all_text)
        avg_confidence = (
            sum(all_confidences) / len(all_confidences) if all_confidences else 0.0
        )

        return OCRResult(
            success=True,
            extracted_text=combined_text,
            text_length=len(combined_text),
            confidence_score=round(avg_confidence, 2),
            word_count=len(combined_text.split()),
        )

    # ------------------------------------------------------------------
    # Internal — image OCR with preprocessing
    # ------------------------------------------------------------------

    def _ocr_image(
        self, image: Image.Image, source_label: str
    ) -> Tuple[str, float]:
        """
        Preprocess image and run Tesseract.
        Returns (extracted_text, average_confidence).
        """
        try:
            preprocessed = self._preprocess(image)
            data = pytesseract.image_to_data(
                preprocessed,
                config=TESSERACT_CONFIG,
                output_type=pytesseract.Output.DICT,
            )

            words: List[str] = []
            confidences: List[float] = []

            for i, text in enumerate(data["text"]):
                word = text.strip()
                if not word:
                    continue
                try:
                    conf = float(data["conf"][i])
                except (ValueError, TypeError):
                    continue
                # Only include tokens with meaningful confidence
                if conf >= MIN_TOKEN_CONFIDENCE:
                    words.append(word)
                    confidences.append(conf)

            extracted_text = " ".join(words)
            avg_confidence = (
                sum(confidences) / len(confidences) if confidences else 0.0
            )

            return extracted_text, avg_confidence

        except Exception as exc:
            logger.error("OCR failed on %s: %s", source_label, exc)
            return "", 0.0

    @staticmethod
    def _preprocess(image: Image.Image) -> Image.Image:
        """
        Preprocessing pipeline for bank document images:
          1. Convert to grayscale
          2. Denoise with fastNlMeansDenoising
          3. Adaptive thresholding (handles uneven lighting from phone photos)
          4. Deskew using Hough line detection

        Returns a PIL Image ready for Tesseract.
        """
        # Step 1: Grayscale
        gray = np.array(image.convert("L"))

        # Step 2: Denoise
        denoised = cv2.fastNlMeansDenoising(gray, h=10)

        # Step 3: Adaptive threshold — handles shadows and uneven scan lighting
        thresh = cv2.adaptiveThreshold(
            denoised,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,   # block size — larger = more robust to uneven lighting
            11,   # constant subtracted from mean
        )

        # Step 4: Deskew
        deskewed = _deskew(thresh)

        return Image.fromarray(deskewed)


def _deskew(image: np.ndarray) -> np.ndarray:
    """
    Correct document skew using moments-based rotation.
    Bank documents photographed by hand are often slightly tilted.
    Skew correction improves Tesseract accuracy significantly.
    """
    try:
        coords = np.column_stack(np.where(image < 128))  # dark pixels
        if len(coords) < 5:
            return image

        angle = cv2.minAreaRect(coords)[-1]

        # minAreaRect returns angles in [-90, 0); correct to [-45, 45)
        if angle < -45:
            angle = 90 + angle

        if abs(angle) < 0.5:
            return image  # Skip rotation for tiny angles (noise)

        h, w = image.shape
        centre = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(centre, angle, 1.0)
        rotated = cv2.warpAffine(
            image, M, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated

    except Exception:
        return image  # Return original if deskew fails

"""
modules/document_preprocessor.py

Converts multi-page PDFs into per-page images for downstream forensic analysis.

FIXES applied vs original:
  - DPI set to 200 (was default 72). At 72 DPI OCR and ELA quality degrade
    severely on standard bank document fonts.
  - Per-document UUID subdirectory: original wrote all pages as page_1.png,
    page_2.png in a shared temp_pages/ directory. Concurrent uploads would
    overwrite each other's files. Now each document gets its own subdirectory.
  - Subdirectory is tied to the document's SHA256 hash for deterministic,
    collision-free naming.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from pdf2image import convert_from_path

from modules.upload_handler import UploadResult

logger = logging.getLogger(__name__)

PDF_DPI = 200  # Minimum DPI for readable bank document analysis


@dataclass
class PreprocessResult:
    success: bool
    image_paths: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)


class DocumentPreprocessor:
    """
    Converts PDF documents to per-page PNG images for image-based
    forensic analysis (ELA, noise, copy-move, font analysis).
    """

    def convert_pdf_to_images(self, pdf_path: str) -> PreprocessResult:
        """
        Convert a PDF to per-page PNG images.

        Each call creates a unique subdirectory based on the PDF file's
        SHA256 hash, ensuring concurrent analyses never overwrite each other.
        """
        try:
            # Use the file's SHA256 for a stable, collision-free subdir name
            file_hash = _sha256_of_file(pdf_path)[:16]
            output_dir = Path("temp_pages") / file_hash
            output_dir.mkdir(parents=True, exist_ok=True)

            pages = convert_from_path(pdf_path, dpi=PDF_DPI)

            image_paths: List[str] = []

            for i, page in enumerate(pages):
                image_path = output_dir / f"page_{i + 1:04d}.png"
                page.save(str(image_path), "PNG")
                image_paths.append(str(image_path))
                logger.debug("Saved page %d → %s", i + 1, image_path)

            logger.info(
                "Converted %d pages from %s at %d DPI",
                len(image_paths), pdf_path, PDF_DPI,
            )

            return PreprocessResult(success=True, image_paths=image_paths)

        except Exception as exc:
            logger.error("PDF conversion failed for %s: %s", pdf_path, exc, exc_info=True)
            return PreprocessResult(success=False, issues=[str(exc)])

    # ------------------------------------------------------------------
    # Create UploadResult from a generated PNG page
    # ------------------------------------------------------------------

    def create_upload_result(self, image_path: str) -> UploadResult:
        """
        Wrap a generated PNG page as an UploadResult so existing
        forensic analyzers can process it without modification.
        """
        path = Path(image_path)
        file_size = path.stat().st_size

        with open(image_path, "rb") as f:
            file_hash = hashlib.sha256(f.read()).hexdigest()

        return UploadResult(
            original_filename=path.name,
            saved_filename=path.name,
            saved_path=str(path.resolve()),
            file_extension=".png",
            file_size_bytes=file_size,
            sha256_hash=file_hash,
            upload_timestamp=datetime.now(timezone.utc).isoformat(),
        )


def _sha256_of_file(file_path: str) -> str:
    """Compute SHA256 of a file for stable subdirectory naming."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

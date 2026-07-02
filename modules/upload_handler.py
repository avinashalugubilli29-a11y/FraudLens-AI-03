"""
modules/upload_handler.py

Handles ingestion of user-uploaded documents: validates basic upload
constraints (extension, size), persists the file to disk under a
collision-free name, and wraps the result in an UploadResult — the
shared data contract consumed by every other module in the pipeline
(file_validator, ocr, ela, font_analysis, copy_move, pdf_analyzer,
analysis_pipeline, etc.).

This module previously existed only by reference (every other module
imported `UploadResult` from here) but the file itself was missing from
the repository. Reconstructed from the field contract used across
file_validator.py, ocr.py, ela.py, copy_move.py, font_analysis.py,
pdf_analyzer.py, document_preprocessor.py, pages/2_Upload.py,
pages/3_Analysis.py, and training/extract_doctamper_features.py.
"""

from __future__ import annotations

import hashlib
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"}
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB

_current_dir = Path(__file__).resolve().parent
_project_root = _current_dir.parent
UPLOAD_DIR = _project_root / "uploads"


class UploadError(Exception):
    """Raised when an uploaded file fails basic ingestion constraints."""


@dataclass
class UploadResult:
    """
    Canonical representation of an ingested file. Every downstream module
    (validation, OCR, forensics, classification, the analysis pipeline,
    and the database layer) depends on exactly these field names.
    """
    original_filename: str
    saved_filename: str
    saved_path: str
    file_extension: str
    file_size_bytes: int
    sha256_hash: str
    upload_timestamp: str


class UploadHandler:
    """
    Accepts a file-like object (e.g. a Streamlit UploadedFile, or any
    object exposing `.name` and `.getbuffer()` / `.read()`), validates it,
    writes it to UPLOAD_DIR under a UUID-based filename, and returns an
    UploadResult.
    """

    def __init__(self, upload_dir: Optional[str] = None) -> None:
        self.upload_dir = Path(upload_dir) if upload_dir else UPLOAD_DIR
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def handle_upload(self, uploaded_file) -> UploadResult:
        original_filename = getattr(uploaded_file, "name", None) or "unknown"
        ext = Path(original_filename).suffix.lower()

        if ext not in ALLOWED_EXTENSIONS:
            raise UploadError(
                f"Unsupported file type '{ext}'. "
                f"Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            )

        data = self._read_bytes(uploaded_file)

        if len(data) == 0:
            raise UploadError("Uploaded file is empty.")
        if len(data) > MAX_FILE_SIZE_BYTES:
            raise UploadError(
                f"File exceeds maximum size of "
                f"{MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
            )

        sha256_hash = hashlib.sha256(data).hexdigest()
        saved_filename = f"{uuid.uuid4().hex}{ext}"
        saved_path = self.upload_dir / saved_filename

        try:
            with open(saved_path, "wb") as out_file:
                out_file.write(data)
        except OSError as exc:
            raise UploadError(f"Failed to save file to disk: {exc}") from exc

        logger.info(
            "Uploaded '%s' -> '%s' (%d bytes, sha256=%s)",
            original_filename, saved_filename, len(data), sha256_hash,
        )

        return UploadResult(
            original_filename=original_filename,
            saved_filename=saved_filename,
            saved_path=str(saved_path.resolve()),
            file_extension=ext,
            file_size_bytes=len(data),
            sha256_hash=sha256_hash,
            upload_timestamp=datetime.now(timezone.utc).isoformat(),
        )

    @staticmethod
    def _read_bytes(uploaded_file) -> bytes:
        """Supports Streamlit's UploadedFile and plain file objects alike."""
        if hasattr(uploaded_file, "getbuffer"):
            return bytes(uploaded_file.getbuffer())
        if hasattr(uploaded_file, "read"):
            data = uploaded_file.read()
            if hasattr(uploaded_file, "seek"):
                try:
                    uploaded_file.seek(0)
                except Exception:
                    pass
            return data
        raise UploadError("Unsupported upload object: no read()/getbuffer().")

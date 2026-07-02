"""
modules/file_validator.py

Magic-byte validation for uploaded banking documents.

FIXES applied vs original:
  - TIFF and BMP extensions were in the allowed list but had no magic byte
    entries, so they always returned detected_type=None and were flagged as
    unknown file type — a false positive on every TIFF/BMP upload.
  - TIFF has two valid signatures (little-endian II and big-endian MM).
  - BMP signature added (BM).
  - Validation score now accounts for TIFF/BMP correctly.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from modules.upload_handler import UploadResult

logger = logging.getLogger("fraudlens.file_validator")

# Magic byte signatures (key: type name, value: one or more byte sequences)
MAGIC_BYTES: dict[str, list[bytes]] = {
    "PDF":  [b"%PDF"],
    "PNG":  [b"\x89PNG\r\n\x1a\n"],
    "JPEG": [b"\xff\xd8\xff"],
    "TIFF": [b"II*\x00", b"MM\x00*"],   # little-endian and big-endian
    "BMP":  [b"BM"],
}

EXTENSION_TO_TYPE: dict[str, str] = {
    ".pdf":  "PDF",
    ".png":  "PNG",
    ".jpg":  "JPEG",
    ".jpeg": "JPEG",
    ".tiff": "TIFF",
    ".tif":  "TIFF",
    ".bmp":  "BMP",
}

# How many bytes to read for magic detection (longest signature = 8 bytes for PNG)
_HEADER_BYTES = 8


@dataclass
class ValidationResult:
    """Result of deep file content validation."""
    is_valid: bool
    validation_score: float
    detected_file_type: Optional[str]
    issues: list = field(default_factory=list)


class FileValidator:
    """
    Validates uploaded files against their expected content via magic bytes.
    Detects 'chameleon' files where a JPEG is renamed to .pdf, etc.
    """

    def validate(self, upload_result: "UploadResult") -> ValidationResult:
        issues: list[str] = []
        file_path = Path(upload_result.saved_path)

        if not file_path.exists():
            return ValidationResult(
                is_valid=False,
                validation_score=0.0,
                detected_file_type=None,
                issues=["File does not exist on disk."],
            )

        if file_path.stat().st_size == 0:
            return ValidationResult(
                is_valid=False,
                validation_score=0.0,
                detected_file_type=None,
                issues=["File is empty (0 bytes)."],
            )

        detected_type = self._detect_type(file_path)
        expected_type = EXTENSION_TO_TYPE.get(upload_result.file_extension.lower())

        score = 1.0

        if detected_type is None:
            issues.append(
                f"Unrecognised file signature for extension "
                f"'{upload_result.file_extension}'."
            )
            score -= 0.5

        elif detected_type != expected_type:
            issues.append(
                f"Content mismatch: file claims to be "
                f"'{upload_result.file_extension}' but contains "
                f"'{detected_type}' data — possible file disguise."
            )
            score = 0.0

        is_valid = score > 0.5 and detected_type is not None

        logger.info(
            "Validation %s for %s: valid=%s score=%.2f detected=%s",
            "passed" if is_valid else "failed",
            upload_result.original_filename,
            is_valid, score, detected_type,
        )

        return ValidationResult(
            is_valid=is_valid,
            validation_score=max(0.0, score),
            detected_file_type=detected_type,
            issues=issues,
        )

    def _detect_type(self, path: Path) -> Optional[str]:
        """Read first _HEADER_BYTES bytes and match against magic signatures."""
        try:
            with open(path, "rb") as f:
                header = f.read(_HEADER_BYTES)
        except OSError as exc:
            logger.error("Cannot read file %s: %s", path, exc)
            return None

        for type_name, signatures in MAGIC_BYTES.items():
            for sig in signatures:
                if header.startswith(sig):
                    return type_name

        return None

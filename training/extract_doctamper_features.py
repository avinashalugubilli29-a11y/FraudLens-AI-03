"""
training/extract_doctamper_features.py  —  Phase 4

WHY THIS FILE CHANGED:
  Phase 2 fixed this script's individual bugs (ground-truth labels,
  copy_move_detected) but it still called each forensic module directly,
  duplicating the exact sequence now centralised in
  modules/analysis_pipeline.py. Any future pipeline change (new module,
  changed thresholds, new fraud_scorer arguments) would silently NOT be
  reflected in the training data, causing train/serve skew.

  Phase 4 makes this script call AnalysisPipeline.run() — the same
  orchestrator used by pages/3_Analysis.py — with persist_to_db=False
  (training runs should not pollute the production audit database).
  The CSV is built from the pipeline's AnalysisResult fields, so the
  training feature set is always in lockstep with live inference.
"""

from __future__ import annotations

import csv
import hashlib
import sys
import tempfile
import os
from io import BytesIO
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import lmdb
from PIL import Image

from modules.upload_handler import UploadResult
from modules.analysis_pipeline import AnalysisPipeline

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

DB_PATH = "dataset/raw/doctamper/DocTamperV1-TrainingSet"
OUTPUT_CSV = "training/features.csv"
LIMIT = 1000   # Maximum images to process (set to None for full dataset)

LABEL_MAP = {b"0": "GENUINE", b"1": "TAMPERED", 0: "GENUINE", 1: "TAMPERED"}

# -----------------------------------------------------------------------
# Single pipeline instance for the whole run
# -----------------------------------------------------------------------

pipeline = AnalysisPipeline()


def _create_upload_result(image_bytes: bytes, filename: str) -> UploadResult:
    """Save image bytes to a temp file and wrap as UploadResult."""
    image = Image.open(BytesIO(image_bytes))
    fd, tmp_path = tempfile.mkstemp(suffix=".png")
    os.close(fd)
    image.save(tmp_path)
    path = Path(tmp_path)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return UploadResult(
        original_filename=filename,
        saved_filename=path.name,
        saved_path=str(path.resolve()),
        file_extension=".png",
        file_size_bytes=path.stat().st_size,
        sha256_hash=sha,
        upload_timestamp=datetime.now(timezone.utc).isoformat(),
    )


# -----------------------------------------------------------------------
# Main extraction loop
# -----------------------------------------------------------------------

env = lmdb.open(DB_PATH, readonly=True, lock=False, readahead=False)

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow([
        "filename",
        "label",                  # GENUINE / TAMPERED — ground truth from DocTamper
        "validation_score",
        "ocr_confidence",
        "ela_score",
        "font_suspicious",
        "font_suspicious_ratio",
        "noise_score",
        "compression_score",
        "copy_move_detected",     # calibrated bool from CopyMoveDetector
        "copy_move_regions",
        "rule_violations",        # NEW — Phase 4: rule engine signal as a feature
        "rule_score",             # NEW — Phase 4: total rule-engine score contribution
    ])

    processed = 0

    with env.begin() as txn:
        cursor = txn.cursor()

        for key, value in cursor:
            if not key.startswith(b"image-"):
                continue

            image_key = key.decode()
            label_key = b"label-" + key[6:]

            raw_label = txn.get(label_key)
            if raw_label is None:
                print(f"No label for {image_key} — skipping")
                continue

            raw_stripped = raw_label.strip()
            try:
                label_int = int(raw_stripped)
                label = LABEL_MAP.get(label_int, "UNKNOWN")
            except ValueError:
                label = LABEL_MAP.get(raw_stripped, "UNKNOWN")

            if label == "UNKNOWN":
                print(f"Unrecognised label '{raw_label}' for {image_key} — skipping")
                continue

            upload_result = _create_upload_result(value, f"{image_key}.png")

            try:
                # Run the SAME pipeline used in production inference.
                # persist_to_db=False keeps training runs out of the
                # live audit database.
                result = pipeline.run(upload_result, persist_to_db=False)

                ocr = result.ocr
                ela = result.ela
                font = result.font
                noise = result.noise
                compression = result.compression
                copy_move = result.copy_move
                validation = result.validation
                rules = result.rules

                writer.writerow([
                    upload_result.original_filename,
                    label,
                    validation.validation_score if validation else 0,
                    ocr.confidence_score if (ocr and ocr.success) else 0,
                    ela.ela_score if (ela and ela.success) else 0,
                    font.suspicious_count if (font and font.success) else 0,
                    font.suspicious_ratio if (font and font.success) else 0,
                    noise.noise_score if (noise and noise.success) else 0,
                    compression.compression_score if (compression and compression.success) else 0,
                    int(copy_move.copy_move_detected) if (copy_move and copy_move.success) else 0,
                    copy_move.suspicious_regions if (copy_move and copy_move.success) else 0,
                    rules.violation_count if (rules and rules.success) else 0,
                    rules.total_rule_score if (rules and rules.success) else 0,
                ])

                processed += 1
                status = f"errors={len(result.errors)}" if result.has_errors else "ok"
                print(f"[{processed}] {image_key} → {label} ({status})")

            except Exception as exc:
                print(f"Skipped {image_key}: {exc}")

            finally:
                try:
                    Path(upload_result.saved_path).unlink(missing_ok=True)
                except Exception:
                    pass

            if LIMIT and processed >= LIMIT:
                break

print()
print("=" * 50)
print("FEATURE EXTRACTION COMPLETED (via unified AnalysisPipeline)")
print("=" * 50)
print(f"CSV       : {OUTPUT_CSV}")
print(f"Processed : {processed}")

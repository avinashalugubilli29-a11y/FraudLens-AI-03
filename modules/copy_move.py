"""
modules/copy_move.py

Copy-Move forgery detection using block-based DCT matching.

Phase 6 calibration changes — root cause: excessive false positives on
genuine banking documents.

PROBLEM:
  Salary slips, bank statements, and cheques contain large amounts of
  inherently repetitive structure: table borders, horizontal rules, column
  separators, background patterns, and repeated label-value pairs.
  The Phase 4 DCT block matcher flagged ALL of these as "copy-move
  tampering" because it lacked two essential filters:

  1. Background suppression — blank/near-blank blocks (white space,
     ruling lines) were being matched against each other. A ruling line
     at row 100 and the same ruling line at row 200 are identical by
     design; they are not tampered copies.

  2. Structural repetition filter — genuine document structure produces
     clusters of matches from many different source blocks, all landing
     in the same grid columns/rows. Actual copy-move forgery (cloned
     stamp, pasted signature, replaced photograph) produces matches that
     originate from ONE concentrated source region and land in ONE
     concentrated destination region. Structural repetition produces a
     much more spatially dispersed match pattern.

FIXES APPLIED:
  - Background block rejection: blocks with Laplacian variance < TEXTURE_MIN
    are skipped entirely (blank paper, pure ruling lines have near-zero
    texture variance and are structurally repeated by design).
  - Source-cluster analysis: after collecting all candidate pairs, we
    examine whether the SOURCE blocks are concentrated in a single region
    (forgery) or spread uniformly across the document (structure).
    Only concentrated-source matches are counted as suspicious.
  - MIN_BLOCK_DISTANCE raised from 40 → 60 pixels to require greater
    spatial separation before flagging.
  - SUSPICIOUS_REGIONS_THRESHOLD raised from 8 → 15.
  - DCT_SIMILARITY_THRESHOLD tightened from 1.5 → 1.0 so only very
    close matches count — reduces noise from near-but-not-identical
    structural elements.
  - Max image dimension for processing raised from 800 → 1000 so we
    are not over-downsampling 200 DPI PDF pages.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Tuple

import cv2
import numpy as np

from modules.upload_handler import UploadResult

logger = logging.getLogger(__name__)

# ── Tuneable constants ───────────────────────────────────────────────────────

# Block side length for DCT analysis (pixels)
BLOCK_SIZE = 16

# L2 distance threshold for two DCT feature vectors to be considered "similar"
# Lower = stricter (fewer false positives). Raised from 1.5 → 1.0
DCT_SIMILARITY_THRESHOLD = 1.0

# Minimum pixel separation between matched block CENTRES.
# Raised from 40 → 60 to avoid matching adjacent table cells.
MIN_BLOCK_DISTANCE = 60

# A result is only flagged when suspicious_regions >= this.
# Raised from 8 → 15.
SUSPICIOUS_REGIONS_THRESHOLD = 15

# Blocks whose Laplacian variance is below this are considered "blank/structural"
# and are excluded from matching. Ruling lines, white space, and plain
# backgrounds all fall below this threshold.
# Empirically: blank paper ≈ 0-2, ruling line ≈ 3-15, text ≈ 50-2000.
TEXTURE_MIN = 20.0

# For the source-cluster test: if the matched SOURCE blocks span more than
# this fraction of the image's shorter dimension, the matches are structural
# repetition, not copy-move. Value = 0.60 (60% of image width/height).
MAX_SOURCE_SPREAD_FRACTION = 0.60

# Maximum long-edge dimension for processing (speed cap).
MAX_DIM = 1000


# ── Result dataclass ─────────────────────────────────────────────────────────

@dataclass
class CopyMoveResult:
    success: bool
    suspicious_regions: int = 0
    total_blocks_compared: int = 0
    match_ratio: float = 0.0
    copy_move_detected: bool = False
    issues: List[str] = field(default_factory=list)


# ── Detector ─────────────────────────────────────────────────────────────────

class CopyMoveDetector:
    """
    Block-based DCT copy-move detector with structural-repetition filter.

    Algorithm:
      1. Resize image to cap processing time.
      2. Reject low-texture blocks (blank paper, ruling lines).
      3. Compute DCT features for each remaining block.
      4. Lexicographically sort feature vectors; compare adjacent pairs.
      5. Accept pairs that are (a) feature-similar AND (b) spatially
         separated by at least MIN_BLOCK_DISTANCE.
      6. Apply source-cluster test: if accepted pair SOURCE blocks are
         spread across > MAX_SOURCE_SPREAD_FRACTION of the image, discard
         as structural repetition.
      7. Flag if accepted pairs >= SUSPICIOUS_REGIONS_THRESHOLD.
    """

    def __init__(
        self,
        block_size: int = BLOCK_SIZE,
        similarity_threshold: float = DCT_SIMILARITY_THRESHOLD,
        min_distance: int = MIN_BLOCK_DISTANCE,
        suspicious_threshold: int = SUSPICIOUS_REGIONS_THRESHOLD,
        texture_min: float = TEXTURE_MIN,
    ) -> None:
        self.block_size = block_size
        self.similarity_threshold = similarity_threshold
        self.min_distance = min_distance
        self.suspicious_threshold = suspicious_threshold
        self.texture_min = texture_min

    # ── Public API ────────────────────────────────────────────────────────────

    def detect(self, upload_result: UploadResult) -> CopyMoveResult:
        ext = upload_result.file_extension.lower()
        if ext not in [".jpg", ".jpeg", ".png"]:
            return CopyMoveResult(
                success=False,
                issues=["Copy-Move detection supports images only (JPG/PNG)."],
            )

        image = cv2.imread(upload_result.saved_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return CopyMoveResult(
                success=False,
                issues=["Failed to load image for copy-move analysis."],
            )

        try:
            suspicious, total = self._detect_copy_move(image)
        except Exception as exc:
            logger.error("Copy-move detection error: %s", exc, exc_info=True)
            return CopyMoveResult(
                success=False,
                issues=[f"Copy-move detection failed: {exc}"],
            )

        ratio = suspicious / total if total > 0 else 0.0
        detected = suspicious >= self.suspicious_threshold

        issues: List[str] = []
        if detected:
            issues.append(
                f"{suspicious} spatially-separated duplicate block pairs detected "
                f"— possible copy-move tampering."
            )

        return CopyMoveResult(
            success=True,
            suspicious_regions=suspicious,
            total_blocks_compared=total,
            match_ratio=round(ratio, 4),
            copy_move_detected=detected,
            issues=issues,
        )

    # ── Internal ──────────────────────────────────────────────────────────────

    def _detect_copy_move(
        self, image: np.ndarray
    ) -> Tuple[int, int]:
        """Returns (suspicious_count, total_comparisons_made)."""
        # 1. Resize
        h, w = image.shape
        if max(h, w) > MAX_DIM:
            scale = MAX_DIM / max(h, w)
            image = cv2.resize(
                image,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
            h, w = image.shape

        b = self.block_size
        step = b // 2  # 50 % overlap

        # 2. Collect textured blocks only
        blocks: list[Tuple[np.ndarray, Tuple[int, int]]] = []

        for r in range(0, h - b, step):
            for c in range(0, w - b, step):
                blk = image[r : r + b, c : c + b].astype(np.float32)

                # Skip low-texture blocks (blank paper, ruling lines)
                lap_var = float(cv2.Laplacian(blk, cv2.CV_64F).var())
                if lap_var < self.texture_min:
                    continue

                dct = cv2.dct(blk)
                feat = self._dct_feature(dct)
                blocks.append((feat, (r, c)))

        if len(blocks) < 2:
            return 0, 0

        # 3. Sort by feature bytes
        blocks.sort(key=lambda x: x[0].tobytes())

        # 4. Compare adjacent sorted pairs
        candidate_pairs: list[Tuple[Tuple[int,int], Tuple[int,int]]] = []
        total = len(blocks) - 1

        for i in range(total):
            f1, (r1, c1) = blocks[i]
            f2, (r2, c2) = blocks[i + 1]

            dist = float(np.linalg.norm(f1 - f2))
            if dist > self.similarity_threshold:
                continue

            spatial = np.sqrt((r1 - r2) ** 2 + (c1 - c2) ** 2)
            if spatial < self.min_distance:
                continue

            candidate_pairs.append(((r1, c1), (r2, c2)))

        if not candidate_pairs:
            return 0, total

        # 5. Source-cluster filter
        # If SOURCE blocks are widely spread, this is structural repetition.
        source_rows = [p[0][0] for p in candidate_pairs]
        source_cols = [p[0][1] for p in candidate_pairs]

        row_spread = max(source_rows) - min(source_rows)
        col_spread = max(source_cols) - min(source_cols)

        max_allowed_spread_r = h * MAX_SOURCE_SPREAD_FRACTION
        max_allowed_spread_c = w * MAX_SOURCE_SPREAD_FRACTION

        # If sources span more than 60 % of the image in either axis,
        # it's structural (table borders, repeated header/footer bands, etc.)
        if row_spread > max_allowed_spread_r or col_spread > max_allowed_spread_c:
            logger.debug(
                "Copy-move: %d candidates discarded as structural repetition "
                "(row_spread=%.0f/%.0f, col_spread=%.0f/%.0f)",
                len(candidate_pairs),
                row_spread, max_allowed_spread_r,
                col_spread, max_allowed_spread_c,
            )
            return 0, total

        return len(candidate_pairs), total

    @staticmethod
    def _dct_feature(dct_block: np.ndarray, n: int = 6) -> np.ndarray:
        """Top-left n×n DCT coefficients as a 1-D feature vector."""
        return dct_block[:n, :n].flatten()

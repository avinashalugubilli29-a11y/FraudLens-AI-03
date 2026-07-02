"""
utils/config.py  —  Phase 3

Centralised settings loader. Reads config/settings.json (written by the
Settings page) and provides typed accessors with safe defaults so that
modules don't each hardcode their own thresholds.

This does NOT change Phase 1/2 module behaviour by default — modules
continue to use their own internal defaults unless explicitly wired to
read from this loader. It is provided as the foundation for Phase 4+
threshold centralisation work and is already used by app.py / Settings.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)

SETTINGS_PATH = Path("config/settings.json")

DEFAULTS: Dict[str, Any] = {
    "ela_high_threshold": 55.0,
    "ela_moderate_threshold": 35.0,
    "font_suspicious_ratio": 0.40,
    "font_min_count": 8,
    "copy_move_block_size": 16,
    "copy_move_min_distance": 40,
    "copy_move_suspicious_threshold": 8,
    "ocr_min_confidence": 25.0,
    "ocr_min_word_count": 10,
    "pdf_dpi": 200,
    "ela_quality": 90,
    "fraud_low_threshold": 20.0,
    "fraud_medium_threshold": 45.0,
    "fraud_high_threshold": 70.0,
    "max_file_size_mb": 25,
}

_cache: Dict[str, Any] | None = None


def load_settings(force_reload: bool = False) -> Dict[str, Any]:
    """
    Load settings from config/settings.json, merged over DEFAULTS.
    Cached in-process; pass force_reload=True to re-read from disk
    (e.g. after the Settings page saves changes).
    """
    global _cache
    if _cache is not None and not force_reload:
        return _cache

    settings = dict(DEFAULTS)

    if SETTINGS_PATH.exists():
        try:
            with open(SETTINGS_PATH, "r") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                settings.update(saved)
        except Exception as exc:
            logger.warning("Failed to load %s: %s — using defaults.", SETTINGS_PATH, exc)

    _cache = settings
    return settings


def get(key: str, default: Any = None) -> Any:
    """Convenience accessor: config.get('ela_high_threshold')."""
    settings = load_settings()
    return settings.get(key, default if default is not None else DEFAULTS.get(key))


def save_settings(settings: Dict[str, Any]) -> None:
    """Persist settings to disk and refresh the in-process cache."""
    global _cache
    SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=2)
    _cache = dict(settings)

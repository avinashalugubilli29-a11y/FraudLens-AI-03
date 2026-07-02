"""
modules/predictor.py  —  Phase 4

WHY THIS FILE CHANGED:
  training/train_model.py now trains on 11 features instead of 9
  (added rule_violations, rule_score from DocumentRulesEngine). A model
  retrained with the Phase 4 scripts expects an 11-column feature vector.
  This predictor must supply exactly that shape or scikit-learn raises
  ValueError: X has N features, but RandomForestClassifier is expecting M.

  BACKWARD COMPATIBILITY: a model trained under Phase 1-3 (9 features,
  no rule_violations/rule_score) will still work — this predictor
  introspects the model's expected feature count via
  model.n_features_in_ and only includes the new columns if the loaded
  model was trained with them. This means dropping a Phase 1-3 model
  file into models/ still functions without forcing an immediate retrain.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import joblib
import pandas as pd

logger = logging.getLogger(__name__)

MODEL_PATH = "models/fraud_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"

# Full Phase 4 feature set, in the exact order train_model.py uses
# (training/train_model.py FEATURE_COLUMNS — must stay in lockstep with
#  training/extract_doctamper_features.py's CSV column order, or a saved
#  model will silently expect a different feature vector shape).
_FULL_FEATURE_ORDER = [
    "validation_score",
    "ocr_confidence",
    "ela_score",
    "font_suspicious",
    "font_suspicious_ratio",
    "noise_score",
    "compression_score",
    "copy_move_detected",
    "copy_move_regions",
    "rule_violations",
    "rule_score",
]

# Legacy (Phase 1-3) feature set — used automatically if a loaded model
# was trained with fewer features (n_features_in_ == 7)
_LEGACY_FEATURE_ORDER = [
    "validation_score",
    "ocr_confidence",
    "ela_score",
    "font_suspicious",
    "noise_score",
    "compression_score",
    "copy_move_detected",
]

# Phase 4 model trained without font_suspicious_ratio/copy_move_regions
# (an earlier mismatched run of train_model.py) — accepted for backward
# compatibility so an already-deployed 9-feature model keeps working.
_PHASE4_NO_RATIO_FEATURE_ORDER = [
    "validation_score",
    "ocr_confidence",
    "ela_score",
    "font_suspicious",
    "noise_score",
    "compression_score",
    "copy_move_detected",
    "rule_violations",
    "rule_score",
]


@dataclass
class PredictionResult:
    success: bool
    prediction: str = "UNKNOWN"
    confidence: float = 0.0
    fraud_probability: float = 0.0
    probabilities: list = None
    error: str = ""

    def __post_init__(self):
        if self.probabilities is None:
            self.probabilities = []


class Predictor:
    """
    Wraps the trained Random Forest model for inference.

    Automatically detects whether the loaded model was trained with the
    Phase 4 feature set (11 features, including rule_violations/rule_score)
    or an earlier Phase 1-3 model (7 features) and builds the correct
    feature vector shape accordingly — so deploying this predictor never
    breaks compatibility with a model trained under an earlier phase.
    """

    def __init__(
        self,
        model_path: str = MODEL_PATH,
        encoder_path: str = ENCODER_PATH,
    ) -> None:
        self.model = None
        self.encoder = None
        self._load_error: str = ""
        self._feature_order: list[str] = _FULL_FEATURE_ORDER

        model_p = Path(model_path)
        encoder_p = Path(encoder_path)

        if not model_p.exists():
            self._load_error = f"Model file not found: {model_path}"
            logger.warning(self._load_error)
            return
        if not encoder_p.exists():
            self._load_error = f"Label encoder not found: {encoder_path}"
            logger.warning(self._load_error)
            return

        try:
            self.model = joblib.load(model_p)
            self.encoder = joblib.load(encoder_p)
            self._feature_order = self._detect_feature_order(self.model)
            logger.info(
                "Loaded fraud model from %s (expects %d features: %s)",
                model_path, len(self._feature_order), self._feature_order,
            )
        except Exception as exc:
            self._load_error = f"Failed to load model: {exc}"
            logger.error(self._load_error)

    @property
    def is_available(self) -> bool:
        return self.model is not None and self.encoder is not None

    @property
    def uses_rule_features(self) -> bool:
        """True if the loaded model was trained with rule_violations/rule_score."""
        return "rule_violations" in self._feature_order

    def predict(
        self,
        validation_score: float = 1.0,
        ocr_confidence: float = 0.0,
        ela_score: float = 0.0,
        font_suspicious: float = 0.0,
        font_suspicious_ratio: float = 0.0,
        noise_score: float = 0.0,
        compression_score: float = 0.0,
        copy_move_detected: bool = False,
        copy_move_regions: int = 0,
        rule_violations: int = 0,
        rule_score: float = 0.0,
    ) -> PredictionResult:
        """
        Run the RF model and return a PredictionResult.

        font_suspicious_ratio / copy_move_regions / rule_violations /
        rule_score are only included in the feature vector if the loaded
        model expects them. Older models silently ignore the arguments
        they don't need, preserving compatibility across Phase 1-3,
        an intermediate Phase 4 model, and the full Phase 4 model.
        """
        if not self.is_available:
            return PredictionResult(success=False, error=self._load_error or "Model not loaded.")

        try:
            all_values = {
                "validation_score": float(validation_score),
                "ocr_confidence": float(ocr_confidence),
                "ela_score": float(ela_score),
                "font_suspicious": float(font_suspicious),
                "font_suspicious_ratio": float(font_suspicious_ratio),
                "noise_score": float(noise_score),
                "compression_score": float(compression_score),
                "copy_move_detected": int(bool(copy_move_detected)),
                "copy_move_regions": int(copy_move_regions),
                "rule_violations": int(rule_violations),
                "rule_score": float(rule_score),
            }

            # Build the feature vector in exactly the order/shape the
            # loaded model expects — handles both Phase 4 and legacy models.
            row = {k: all_values[k] for k in self._feature_order}
            sample = pd.DataFrame([row])

            raw_pred = self.model.predict(sample)[0]
            probas = self.model.predict_proba(sample)[0].tolist()
            confidence = max(probas) * 100.0
            label: str = self.encoder.inverse_transform([raw_pred])[0]

            classes = list(self.encoder.classes_)
            fraud_prob = sum(p for cls, p in zip(classes, probas) if cls != "LOW" and cls != "GENUINE")
            fraud_prob = min(100.0, fraud_prob * 100.0)

            return PredictionResult(
                success=True,
                prediction=label,
                confidence=round(confidence, 2),
                fraud_probability=round(fraud_prob, 2),
                probabilities=probas,
            )

        except Exception as exc:
            logger.error("Prediction failed: %s", exc, exc_info=True)
            return PredictionResult(success=False, error=str(exc))

    def predict_from_results(
        self,
        validation_result=None,
        ocr_result=None,
        ela_result=None,
        font_result=None,
        noise_result=None,
        compression_result=None,
        copy_move_result=None,
        rules_result=None,   # NEW — Phase 4
    ) -> PredictionResult:
        """
        Convenience wrapper: extract feature values from pipeline result
        objects and call predict(). All arguments optional; missing
        results default to zero-signal values.
        """
        return self.predict(
            validation_score=getattr(validation_result, "validation_score", 1.0),
            ocr_confidence=getattr(ocr_result, "confidence_score", 0.0),
            ela_score=getattr(ela_result, "ela_score", 0.0) if ela_result else 0.0,
            font_suspicious=getattr(font_result, "suspicious_count", 0.0) if font_result else 0.0,
            font_suspicious_ratio=getattr(font_result, "suspicious_ratio", 0.0) if font_result else 0.0,
            noise_score=getattr(noise_result, "noise_score", 0.0) if noise_result else 0.0,
            compression_score=getattr(compression_result, "compression_score", 0.0) if compression_result else 0.0,
            copy_move_detected=getattr(copy_move_result, "copy_move_detected", False) if copy_move_result else False,
            copy_move_regions=getattr(copy_move_result, "suspicious_regions", 0) if copy_move_result else 0,
            rule_violations=getattr(rules_result, "violation_count", 0) if rules_result else 0,
            rule_score=getattr(rules_result, "total_rule_score", 0.0) if rules_result else 0.0,
        )

    @staticmethod
    def _detect_feature_order(model) -> list[str]:
        """
        Determine which feature set a loaded model expects by its
        n_features_in_ attribute (set by scikit-learn at fit time).
        Recognizes three known shapes:
          7  -> Phase 1-3 legacy model
          9  -> intermediate Phase 4 model (rule features, no ratio/regions)
          11 -> full Phase 4 model (matches train_model.py exactly)
        Falls back to the full Phase 4 order if the attribute is absent
        (older sklearn versions) or doesn't match any known shape.
        """
        n = getattr(model, "n_features_in_", None)
        if n == len(_LEGACY_FEATURE_ORDER):
            logger.info("Detected legacy (Phase 1-3) model — %d features.", n)
            return _LEGACY_FEATURE_ORDER
        if n == len(_PHASE4_NO_RATIO_FEATURE_ORDER):
            logger.info("Detected intermediate Phase 4 model — %d features.", n)
            return _PHASE4_NO_RATIO_FEATURE_ORDER
        if n == len(_FULL_FEATURE_ORDER):
            return _FULL_FEATURE_ORDER
        if n is not None:
            logger.warning(
                "Model expects %d features which matches none of the known "
                "shapes (legacy=%d, intermediate=%d, full=%d). Defaulting to "
                "the full Phase 4 order — predictions may fail. Consider "
                "retraining with train_model.py.",
                n, len(_LEGACY_FEATURE_ORDER),
                len(_PHASE4_NO_RATIO_FEATURE_ORDER), len(_FULL_FEATURE_ORDER),
            )
        return _FULL_FEATURE_ORDER

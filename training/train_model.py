"""
training/train_model.py  —  Phase 4

WHY THIS FILE CHANGED:
  training/extract_doctamper_features.py now emits two additional columns
  (rule_violations, rule_score) sourced from DocumentRulesEngine via the
  unified AnalysisPipeline. The model's FEATURE_COLUMNS must include them,
  otherwise the saved model expects a different feature vector shape than
  what modules/predictor.py supplies at inference time, causing a runtime
  shape-mismatch crash the first time a prediction is made.

  modules/predictor.py is updated in lockstep (see that file) to pass
  rule_violations and rule_score into predict(), keeping training and
  inference feature vectors identical.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder

# -----------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------

CSV_PATH     = "training/features.csv"
MODEL_PATH   = "models/fraud_model.pkl"
ENCODER_PATH = "models/label_encoder.pkl"
META_PATH    = "models/model_metadata.json"

FEATURE_COLUMNS = [
    "validation_score",
    "ocr_confidence",
    "ela_score",
    "font_suspicious",
    "font_suspicious_ratio",
    "noise_score",
    "compression_score",
    "copy_move_detected",
    "copy_move_regions",
    "rule_violations",   # NEW — Phase 4
    "rule_score",         # NEW — Phase 4
]

TARGET_COLUMN = "label"   # GENUINE / TAMPERED ground truth from DocTamper

# -----------------------------------------------------------------------
# Load dataset
# -----------------------------------------------------------------------

print("=" * 60)
print("FraudLens AI — Model Training (Phase 4: with rule-engine features)")
print("=" * 60)

df = pd.read_csv(CSV_PATH)
print(f"\nDataset: {len(df)} samples")
print(f"Label distribution:\n{df[TARGET_COLUMN].value_counts()}\n")

# -----------------------------------------------------------------------
# Prepare features
# -----------------------------------------------------------------------

df["copy_move_detected"] = (
    df["copy_move_detected"]
    .astype(str).str.strip()
    .map({"1": 1, "0": 0, "True": 1, "False": 0})
    .fillna(0)
    .astype(int)
)

for col in FEATURE_COLUMNS:
    if col not in df.columns:
        print(f"WARNING: Feature '{col}' missing from CSV — filling with 0. "
              f"Re-run training/extract_doctamper_features.py to regenerate "
              f"features.csv with the current pipeline.")
        df[col] = 0

X = df[FEATURE_COLUMNS].fillna(0)

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df[TARGET_COLUMN])

print(f"Classes: {list(label_encoder.classes_)}")
print(f"Features ({len(FEATURE_COLUMNS)}): {FEATURE_COLUMNS}\n")

# -----------------------------------------------------------------------
# Train / test split
# -----------------------------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y,
)
print(f"Training: {len(X_train)} samples | Test: {len(X_test)} samples\n")

# -----------------------------------------------------------------------
# Random Forest with class balancing
# -----------------------------------------------------------------------

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

# -----------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------

predictions = model.predict(X_test)
probas = model.predict_proba(X_test)

print("=" * 60)
print("EVALUATION RESULTS")
print("=" * 60)

accuracy = accuracy_score(y_test, predictions)
print(f"\nAccuracy : {accuracy:.4f}")

if len(label_encoder.classes_) == 2:
    auc = roc_auc_score(y_test, probas[:, 1])
    print(f"ROC-AUC  : {auc:.4f}")

print(f"\n{classification_report(y_test, predictions, target_names=label_encoder.classes_)}")
print("Confusion Matrix:")
print(confusion_matrix(y_test, predictions))

print("\n5-Fold Cross-Validation:")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=cv, scoring="f1_weighted")
print(f"F1 (weighted) : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

# -----------------------------------------------------------------------
# Feature Importance
# -----------------------------------------------------------------------

importance_df = pd.DataFrame({
    "Feature": FEATURE_COLUMNS,
    "Importance": model.feature_importances_,
}).sort_values("Importance", ascending=False)

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)
print(importance_df.to_string(index=False))

# -----------------------------------------------------------------------
# Save model + metadata
# -----------------------------------------------------------------------

Path("models").mkdir(exist_ok=True)
joblib.dump(model, MODEL_PATH)
joblib.dump(label_encoder, ENCODER_PATH)

metadata = {
    "trained_at": datetime.now().isoformat(),
    "training_samples": int(len(X_train)),
    "test_samples": int(len(X_test)),
    "accuracy": round(float(accuracy), 4),
    "features": FEATURE_COLUMNS,
    "classes": list(label_encoder.classes_),
    "target": TARGET_COLUMN,
    "n_estimators": model.n_estimators,
    "feature_importances": {
        f: round(float(v), 6) for f, v in zip(FEATURE_COLUMNS, model.feature_importances_)
    },
    "pipeline_version": "phase4-unified",
}

with open(META_PATH, "w") as f:
    json.dump(metadata, f, indent=2)

print("\n" + "=" * 60)
print("MODEL SAVED")
print("=" * 60)
print(f"Model    : {MODEL_PATH}")
print(f"Encoder  : {ENCODER_PATH}")
print(f"Metadata : {META_PATH}")
print(f"\nIMPORTANT: modules/predictor.py has been updated to accept the new")
print(f"rule_violations / rule_score features. Both must be deployed together.")

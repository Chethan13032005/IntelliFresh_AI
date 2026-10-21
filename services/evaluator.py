"""Model evaluation helpers for IntelliFresh AI.

Computes classification and regression metrics:
- Accuracy, Precision, Recall, Macro-F1
- Per-class metrics and confusion matrix
- Model metadata, device runtime, evaluation date & sample counts
- Regression evaluation utilities (MAE, RMSE, R²) for multimodal targets
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts" / "freshness"


def get_freshness_baseline_metrics() -> dict[str, Any] | None:
    """Load the saved Fresh/Stale evaluation report from the project artifact."""
    metrics_file = ARTIFACTS_DIR / "baseline_validation.json"
    if not metrics_file.exists():
        return None
    try:
        with metrics_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        data["evaluation_source"] = "Saved evaluation artifact (artifacts/freshness/baseline_validation.json)"
        data["model_name"] = "MobileNetV2 Freshness Classifier"
        data["classes"] = ["Fresh", "Stale"]
        return data
    except Exception:
        return None


def get_training_history() -> list[dict[str, Any]]:
    """Loads actual epoch-by-epoch training progression from history.json."""
    hist_file = ARTIFACTS_DIR / "history.json"
    if not hist_file.exists():
        return []
    try:
        with hist_file.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def evaluate_predictions(y_true: list[int] | np.ndarray, y_pred: list[int] | np.ndarray, target_names: list[str] | None = None) -> dict[str, Any]:
    """Calculates classification metrics on verified ground-truth and predictions."""
    target_names = target_names or ["Fresh", "Stale"]
    labels = list(range(len(target_names)))
    
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    report = classification_report(y_true, y_pred, labels=labels, target_names=target_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    
    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class": report,
        "confusion_matrix": cm,
        "sample_count": len(y_true),
    }


def evaluate_shelf_life_regression(y_true: list[float] | np.ndarray, y_pred: list[float] | np.ndarray, target_type: str = "synthetic") -> dict[str, Any]:
    """Evaluates shelf-life predictions against verified observed or designated synthetic targets.
    
    Target types: 'observed_sensor_experiments' or 'synthetic_development_targets'.
    Never presents synthetic targets as experimentally observed real shelf life.
    """
    y_true = np.asarray(y_true, dtype=np.float32)
    y_pred = np.asarray(y_pred, dtype=np.float32)
    
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 else 0.0
    
    return {
        "timestamp": datetime.datetime.now().isoformat(),
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "r2_score": round(r2, 3),
        "sample_count": len(y_true),
        "target_type": target_type,
        "is_synthetic": target_type != "observed_sensor_experiments",
    }

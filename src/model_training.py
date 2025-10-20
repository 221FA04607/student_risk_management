from __future__ import annotations

from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from joblib import dump


def train_and_select_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[Any, Dict[str, Any]]:
    candidates: Dict[str, Any] = {
        "logreg": LogisticRegression(max_iter=1000),
        "rf": RandomForestClassifier(n_estimators=200, random_state=42),
    }

    best_name = None
    best_model = None
    best_f1 = -1.0
    metrics_by_model: Dict[str, Dict[str, float]] = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, preds, average="binary", zero_division=0
        )
        metrics_by_model[name] = {
            "accuracy": float(acc),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_name = name

    assert best_model is not None and best_name is not None
    return best_model, {"best_model": best_name, "metrics": metrics_by_model}


def save_model_bundle(
    model: Any,
    preprocessor: Any,
    feature_names: list,
    path: str = "outputs/risk_model.pkl",
) -> None:
    from os import makedirs
    from os.path import dirname

    makedirs(dirname(path), exist_ok=True)

    bundle = {
        "model": model,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
    }
    dump(bundle, path)

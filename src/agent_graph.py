from __future__ import annotations

from typing import Dict, Any
import pandas as pd
import numpy as np
from joblib import load

from .data_preprocessing import analyze_dataset, preprocess, TARGET_COLUMN
from .model_training import train_and_select_model, save_model_bundle
from .alert_system import generate_alerts
from .interventions import recommend_interventions


class DataAnalyzerNode:
    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        return analyze_dataset(df)


class ModelTrainerNode:
    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        X_train, X_test, y_train, y_test, preprocessor, feature_names = preprocess(df)
        model, model_info = train_and_select_model(X_train, y_train, X_test, y_test)
        save_model_bundle(model, preprocessor, feature_names)
        return {"model_info": model_info, "feature_names": feature_names}


class RiskEvaluatorNode:
    def run(self, df: pd.DataFrame) -> pd.DataFrame:
        bundle = load("outputs/risk_model.pkl")
        model = bundle["model"]
        preprocessor = bundle["preprocessor"]

        X = df.drop(columns=[TARGET_COLUMN], errors="ignore")
        X_t = preprocessor.transform(X)
        # handle models without predict_proba
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_t)[:, 1]
        else:
            proba = model.predict(X_t)
            if proba.ndim > 1:
                proba = proba[:, 0]
            proba = (proba - np.min(proba)) / (np.max(proba) - np.min(proba) + 1e-8)

        out = df.copy()
        out["risk_score"] = proba
        return out


class AlertGeneratorNode:
    def run(self, predictions: pd.DataFrame) -> Dict[str, Any]:
        alerts = generate_alerts(predictions)
        return {"alerts": alerts}


class InterventionRecommenderNode:
    def run(self, predictions: pd.DataFrame) -> pd.DataFrame:
        enriched = predictions.copy()
        recs = predictions.apply(recommend_interventions, axis=1, result_type="expand")
        enriched = pd.concat([enriched, recs], axis=1)
        return enriched


class AgentPipeline:
    def __init__(self) -> None:
        self.analyzer = DataAnalyzerNode()
        self.trainer = ModelTrainerNode()
        self.evaluator = RiskEvaluatorNode()
        self.alerter = AlertGeneratorNode()
        self.recommender = InterventionRecommenderNode()

    def run(self, df: pd.DataFrame) -> Dict[str, Any]:
        analysis = self.analyzer.run(df)
        train_info = self.trainer.run(df)
        preds = self.evaluator.run(df)
        alerts_info = self.alerter.run(preds)
        enriched = self.recommender.run(preds)
        return {
            "analysis": analysis,
            "train_info": train_info,
            "alerts": alerts_info.get("alerts", []),
            "predictions": enriched,
        }

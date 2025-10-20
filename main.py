from __future__ import annotations

import argparse
import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from joblib import load

from src.data_preprocessing import load_dataset
from src.agent_graph import AgentPipeline
from src.model_training import save_model_bundle


def ensure_outputs() -> None:
    os.makedirs("outputs", exist_ok=True)


def plot_risk_distribution(preds: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 3))
    sns.histplot(preds["risk_score"], bins=10, kde=True, ax=ax)
    fig.tight_layout()
    fig.savefig("outputs/risk_distribution.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/sample_students.csv")
    args = parser.parse_args()

    ensure_outputs()

    df = load_dataset(args.data)

    pipeline = AgentPipeline()
    result = pipeline.run(df)

    print("Analysis:")
    print(result["analysis"]) 

    print("Model Info:")
    print(result["train_info"]) 

    preds = result["predictions"]
    preds.to_csv("outputs/predictions.csv", index=False)
    plot_risk_distribution(preds)

    # Feature importance plot if RF selected
    try:
        bundle = load("outputs/risk_model.pkl")
        model = bundle["model"]
        feature_names = bundle.get("feature_names", [])
        if hasattr(model, "feature_importances_") and feature_names:
            importances = model.feature_importances_
            order = np.argsort(importances)[::-1][:20]
            top_names = [feature_names[i] for i in order]
            top_vals = importances[order]
            plt.figure(figsize=(8, 4))
            sns.barplot(x=top_vals, y=top_names, orient="h")
            plt.tight_layout()
            plt.savefig("outputs/feature_importance.png")
    except Exception:
        pass

    # Print alerts summary
    alerts = result["alerts"]
    if alerts:
        print("\nAlerts generated:")
        for a in alerts:
            print(f"ALERT: Student {a['student_id']} ({a['name']}) | Level: {a['risk_level']} ({a['risk_percent']}) | Reasons: {a['reasons']}")
    else:
        print("\nNo alerts above threshold.")


if __name__ == "__main__":
    main()

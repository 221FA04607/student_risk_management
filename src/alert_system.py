from __future__ import annotations

from typing import List, Dict
import os
import pandas as pd

ALERTS_PATH = "outputs/alerts.csv"


def risk_to_level(score: float) -> str:
    if score >= 0.7:
        return "HIGH"
    if score >= 0.4:
        return "MEDIUM"
    return "LOW"


def generate_alerts(predictions: pd.DataFrame, threshold: float = 0.7) -> List[Dict[str, str]]:
    alerts: List[Dict[str, str]] = []
    os.makedirs(os.path.dirname(ALERTS_PATH), exist_ok=True)

    for _, row in predictions.iterrows():
        if float(row.get("risk_score", 0.0)) >= threshold:
            alert = {
                "student_id": str(row.get("student_id", "")),
                "name": str(row.get("name", "")),
                "risk_level": risk_to_level(float(row["risk_score"])),
                "risk_percent": f"{float(row['risk_score'])*100:.0f}%",
                "reasons": str(row.get("reasons", "")),
            }
            alerts.append(alert)

    if alerts:
        df = pd.DataFrame(alerts)
        write_header = not os.path.exists(ALERTS_PATH)
        df.to_csv(ALERTS_PATH, mode="a", header=write_header, index=False)

    return alerts

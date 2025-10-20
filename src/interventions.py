from __future__ import annotations

from typing import Dict, Any, List
import pandas as pd


def recommend_interventions(row: pd.Series) -> Dict[str, Any]:
    suggestions: List[str] = []
    reasons: List[str] = []

    attendance = float(row.get("attendance_rate", 1.0))
    grade = float(row.get("avg_grade", 100))
    participation = float(row.get("participation_score", 10))

    if attendance < 0.75:
        suggestions.append("Schedule attendance counseling and parent contact")
        reasons.append("Low attendance")
    if grade < 65:
        suggestions.append("Assign tutoring and weekly progress check-ins")
        reasons.append("Low grades")
    if participation < 5:
        suggestions.append("Encourage group study and class participation tasks")
        reasons.append("Low participation")

    if not suggestions:
        suggestions.append("Maintain regular feedback and positive reinforcement")

    return {
        "reasons": ", ".join(reasons) if reasons else "",
        "suggested_intervention": " + ".join(suggestions),
    }

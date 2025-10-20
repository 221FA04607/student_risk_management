from __future__ import annotations

from typing import Tuple, List, Optional, Dict, Any
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

TARGET_COLUMN = "at_risk"


def load_dataset(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def analyze_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "num_rows": len(df),
        "num_columns": df.shape[1],
        "columns": list(df.columns),
        "missing_counts": df.isna().sum().to_dict(),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
    }
    return summary


def build_preprocessor(
    df: pd.DataFrame,
    drop_columns: Optional[List[str]] = None,
) -> Tuple[ColumnTransformer, List[str], List[str]]:
    if drop_columns is None:
        drop_columns = []

    candidate_features = [
        c for c in df.columns if c not in {TARGET_COLUMN, *drop_columns}
    ]

    numeric_features = [
        c for c in candidate_features if pd.api.types.is_numeric_dtype(df[c])
    ]
    categorical_features = [c for c in candidate_features if c not in numeric_features]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor: ColumnTransformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_features),
            ("cat", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    return preprocessor, numeric_features, categorical_features


essential_columns = [
    "student_id",
    "name",
    "attendance_rate",
    "avg_grade",
    "assignments_completed",
    "behavioral_score",
    "participation_score",
]


def preprocess(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    drop_columns: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer, List[str]]:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in dataset.")

    for col in essential_columns:
        if col not in df.columns and col != TARGET_COLUMN:
            df[col] = np.nan

    preprocessor, num_feats, cat_feats = build_preprocessor(df, drop_columns=drop_columns)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN].astype(int).values

    stratify = y if len(np.unique(y)) > 1 else None
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    X_train = preprocessor.fit_transform(X_train_df)
    X_test = preprocessor.transform(X_test_df)

    feature_names: List[str] = []
    if num_feats:
        feature_names.extend(num_feats)
    if cat_feats:
        ohe: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["ohe"]
        cat_ohe_names = list(ohe.get_feature_names_out(cat_feats))
        feature_names.extend(cat_ohe_names)

    return X_train, X_test, y_train, y_test, preprocessor, feature_names

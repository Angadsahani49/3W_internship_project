"""Train, evaluate, and save the laptop price prediction model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, prepare_features

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "laptops.csv"
MODEL_PATH = BASE_DIR / "laptop_price_model.joblib"
METADATA_PATH = BASE_DIR / "model_metadata.json"


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing transformer for categorical and numeric features."""
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("num", StandardScaler(), NUMERIC_FEATURES),
        ]
    )


def build_candidate_models() -> dict[str, Any]:
    """Return candidate regression estimators for model selection."""
    return {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            max_depth=14,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=42,
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.05,
            max_depth=6,
            random_state=42,
        ),
    }


def train_and_save(
    data_path: Path = DATA_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
) -> dict[str, Any]:
    """Load dataset, compare candidate models, and persist the best pipeline."""
    df = pd.read_csv(data_path)
    X = prepare_features(df)
    y = pd.to_numeric(df["Price"], errors="coerce")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    results: list[dict[str, Any]] = []
    best_name = ""
    best_cv_rmse = float("inf")

    for name, estimator in build_candidate_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "r2": "r2",
                "rmse": "neg_root_mean_squared_error",
                "mae": "neg_mean_absolute_error",
            },
            n_jobs=-1,
        )
        cv_rmse = float(-np.mean(scores["test_rmse"]))
        cv_mae = float(-np.mean(scores["test_mae"]))
        cv_r2 = float(np.mean(scores["test_r2"]))

        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        test_rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        test_mae = float(mean_absolute_error(y_test, preds))
        test_r2 = float(r2_score(y_test, preds))

        results.append(
            {
                "model": name,
                "cv_r2": round(cv_r2, 4),
                "cv_rmse": round(cv_rmse, 2),
                "cv_mae": round(cv_mae, 2),
                "test_r2": round(test_r2, 4),
                "test_rmse": round(test_rmse, 2),
                "test_mae": round(test_mae, 2),
            }
        )

        if cv_rmse < best_cv_rmse:
            best_cv_rmse = cv_rmse
            best_name = name

    best_estimator = build_candidate_models()[best_name]
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", best_estimator),
        ]
    )
    final_pipeline.fit(X, y)
    joblib.dump(final_pipeline, model_path)

    cleaned_df = df.copy()
    for col in [
        "CompanyName",
        "TypeOfLaptop",
        "ScreenResolution",
        "Cpu",
        "Ram",
        "Memory",
        "Gpu",
        "OpSys",
    ]:
        cleaned_df[col] = cleaned_df[col].astype(str).str.strip()

    options = {
        "CompanyName": sorted(cleaned_df["CompanyName"].unique().tolist()),
        "TypeOfLaptop": sorted(cleaned_df["TypeOfLaptop"].unique().tolist()),
        "ScreenResolution": sorted(cleaned_df["ScreenResolution"].unique().tolist()),
        "Cpu": sorted(cleaned_df["Cpu"].unique().tolist()),
        "Ram": sorted(
            cleaned_df["Ram"].unique().tolist(),
            key=lambda x: int("".join(ch for ch in x if ch.isdigit()) or 0),
        ),
        "Memory": sorted(cleaned_df["Memory"].unique().tolist()),
        "Gpu": sorted(cleaned_df["Gpu"].unique().tolist()),
        "OpSys": sorted(cleaned_df["OpSys"].unique().tolist()),
        "Inches_min": round(float(cleaned_df["Inches"].min()), 2),
        "Inches_max": round(float(cleaned_df["Inches"].max()), 2),
        "Inches_default": round(float(cleaned_df["Inches"].median()), 2),
        "Weight_min": round(float(cleaned_df["Weight"].min()), 2),
        "Weight_max": round(float(cleaned_df["Weight"].max()), 2),
        "Weight_default": round(float(cleaned_df["Weight"].median()), 2),
        "Price_min": round(float(cleaned_df["Price"].min()), 2),
        "Price_max": round(float(cleaned_df["Price"].max()), 2),
        "Price_mean": round(float(cleaned_df["Price"].mean()), 2),
    }

    metadata = {
        "best_model": best_name,
        "dataset_rows": int(len(df)),
        "model_comparison": results,
        "options": options,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    info = train_and_save()
    print(f"Best model: {info['best_model']}")
    for row in info["model_comparison"]:
        print(row)

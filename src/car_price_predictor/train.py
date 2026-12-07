"""Train, benchmark, and persist Scikit-Learn regression pipelines for car price prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from car_price_predictor.config import (
    CATEGORICAL_FEATURES,
    CLEANED_DATA_PATH,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)
from car_price_predictor.features import engineer_features, select_model_features
from car_price_predictor.preprocessing import clean_car_dataframe


def build_preprocessor() -> ColumnTransformer:
    """Create the Scikit-Learn ColumnTransformer for numeric and categorical features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def get_candidate_models() -> dict[str, Any]:
    """Return candidate Scikit-Learn regression estimators to benchmark."""
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=16,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            max_depth=18,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250,
            learning_rate=0.06,
            max_depth=4,
            subsample=0.9,
            random_state=RANDOM_STATE,
        ),
    }


def build_pipeline(estimator: Any) -> Pipeline:
    """Assemble preprocessing and regression estimator into a single Pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", estimator),
        ]
    )


def _build_metadata(cleaned_df: pd.DataFrame) -> dict[str, Any]:
    """Extract UI dropdown options and per-model reference specs from cleaned data."""
    brands_catalog: dict[str, dict[str, Any]] = {}
    for brand, brand_df in cleaned_df.groupby("brand"):
        models_info: dict[str, dict[str, Any]] = {}
        for model_name, model_df in brand_df.groupby("model"):
            models_info[str(model_name)] = {
                "engine_cc": int(round(model_df["engine_cc"].median())),
                "max_power_bhp": round(float(model_df["max_power_bhp"].median()), 1),
                "mileage_kmpl": round(float(model_df["mileage_kmpl"].median()), 2),
                "seats": int(round(model_df["seats"].median())),
                "fuel_types": sorted(model_df["fuel_type"].dropna().unique().tolist()),
                "transmissions": sorted(model_df["transmission"].dropna().unique().tolist()),
                "median_price": round(float(model_df[TARGET_COLUMN].median()), 2),
                "count": int(len(model_df)),
            }
        brands_catalog[str(brand)] = dict(sorted(models_info.items()))

    return {
        "brands": dict(sorted(brands_catalog.items())),
        "fuel_types": sorted(cleaned_df["fuel_type"].dropna().unique().tolist()),
        "seller_types": sorted(cleaned_df["seller_type"].dropna().unique().tolist()),
        "transmissions": sorted(cleaned_df["transmission"].dropna().unique().tolist()),
        "owners": [
            "First Owner",
            "Second Owner",
            "Third Owner",
            "Fourth & Above Owner",
        ],
        "year_range": [int(cleaned_df["year"].min()), int(cleaned_df["year"].max())],
        "price_stats": {
            "min": round(float(cleaned_df[TARGET_COLUMN].min()), 2),
            "median": round(float(cleaned_df[TARGET_COLUMN].median()), 2),
            "mean": round(float(cleaned_df[TARGET_COLUMN].mean()), 2),
            "max": round(float(cleaned_df[TARGET_COLUMN].max()), 2),
        },
        "total_records": int(len(cleaned_df)),
    }


def train_and_evaluate(
    raw_data_path: Path = RAW_DATA_PATH,
    cleaned_data_path: Path = CLEANED_DATA_PATH,
    model_path: Path = MODEL_PATH,
    metrics_path: Path = METRICS_PATH,
    metadata_path: Path = METADATA_PATH,
) -> dict[str, Any]:
    """Run full preprocessing, feature engineering, model benchmarking, and persistence."""
    if not raw_data_path.exists():
        from data.generate_dataset import main as generate_main

        generate_main()

    raw_df = pd.read_csv(raw_data_path)
    cleaned_df, cleaning_report = clean_car_dataframe(raw_df, is_training=True)

    cleaned_data_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_data_path, index=False)

    featured_df = engineer_features(cleaned_df)
    X = select_model_features(featured_df)
    y = featured_df[TARGET_COLUMN].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    benchmark_results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Pipeline] = {}
    test_predictions_by_model: dict[str, np.ndarray] = {}

    for name, estimator in get_candidate_models().items():
        pipeline = build_pipeline(estimator)
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="r2", n_jobs=-1)
        pipeline.fit(X_train, y_train)

        y_pred = np.clip(pipeline.predict(X_test), 0.3, None)
        rmse = float(root_mean_squared_error(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        r2 = float(r2_score(y_test, y_pred))
        mape = float(mean_absolute_percentage_error(y_test, y_pred) * 100.0)

        benchmark_results.append(
            {
                "model": name,
                "r2": round(r2, 4),
                "rmse_lakhs": round(rmse, 4),
                "mae_lakhs": round(mae, 4),
                "mape_pct": round(mape, 2),
                "cv_r2_mean": round(float(cv_scores.mean()), 4),
                "cv_r2_std": round(float(cv_scores.std()), 4),
            }
        )
        fitted_pipelines[name] = pipeline
        test_predictions_by_model[name] = y_pred

    benchmark_results.sort(key=lambda item: (-item["r2"], item["rmse_lakhs"]))
    best_entry = benchmark_results[0]
    best_model_name = best_entry["model"]
    best_test_pipeline = fitted_pipelines[best_model_name]

    # Compute permutation importance on the held-out test set for explainability
    perm = permutation_importance(
        best_test_pipeline,
        X_test,
        y_test,
        n_repeats=8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    feature_importance = sorted(
        [
            {
                "feature": col,
                "importance_mean": round(float(mean), 4),
                "importance_std": round(float(std), 4),
            }
            for col, mean, std in zip(X_test.columns, perm.importances_mean, perm.importances_std)
        ],
        key=lambda item: item["importance_mean"],
        reverse=True,
    )

    # Sample actual vs predicted pairs from the held-out test split for diagnostics
    best_preds = test_predictions_by_model[best_model_name]
    diagnostics_sample = [
        {
            "actual": round(float(act), 2),
            "predicted": round(float(pred), 2),
            "car": f"{row['brand']} {row['model']} ({int(row['year'])})",
        }
        for act, pred, (_, row) in zip(y_test.iloc[:150], best_preds[:150], X_test.iloc[:150].iterrows())
    ]

    # Refit the winning architecture on the full cleaned dataset for deployment
    final_pipeline = build_pipeline(get_candidate_models()[best_model_name])
    final_pipeline.fit(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, model_path)

    metrics_payload = {
        "best_model": best_model_name,
        "best_metrics": best_entry,
        "model_comparison": benchmark_results,
        "feature_importance": feature_importance,
        "cleaning_report": cleaning_report,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "diagnostics_sample": diagnostics_sample,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    metadata_payload = _build_metadata(cleaned_df)
    metadata_path.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    return metrics_payload


def main() -> None:
    metrics = train_and_evaluate()
    print(f"Best model: {metrics['best_model']}")
    print(
        f"Test R2: {metrics['best_metrics']['r2']:.4f} | "
        f"RMSE: {metrics['best_metrics']['rmse_lakhs']:.4f} Lakhs | "
        f"MAE: {metrics['best_metrics']['mae_lakhs']:.4f} Lakhs"
    )
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()

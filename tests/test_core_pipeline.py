"""Unit and integration tests for data preprocessing, feature engineering, training, and inference."""

from __future__ import annotations

import pandas as pd
import pytest

from car_price_predictor.config import MODEL_PATH
from car_price_predictor.features import MODEL_INPUT_FEATURES, engineer_features, select_model_features
from car_price_predictor.predict import CarSpecs, load_model, predict_price
from car_price_predictor.preprocessing import clean_car_dataframe, extract_numeric
from data.generate_dataset import generate_car_dataset


def test_extract_numeric_parses_units_and_numbers() -> None:
    raw = pd.Series(["18.6 kmpl", "24.35 km/kg", "1197 CC", "88.5 bhp", None, "bad"])
    parsed = extract_numeric(raw)
    assert parsed.iloc[0] == pytest.approx(18.6)
    assert parsed.iloc[1] == pytest.approx(24.35)
    assert parsed.iloc[2] == pytest.approx(1197.0)
    assert parsed.iloc[3] == pytest.approx(88.5)
    assert pd.isna(parsed.iloc[4])
    assert pd.isna(parsed.iloc[5])


def test_clean_car_dataframe_handles_duplicates_outliers_and_missing() -> None:
    raw_df = generate_car_dataset(n_samples=120, seed=7)
    cleaned_df, report = clean_car_dataframe(raw_df, is_training=True)

    assert report["duplicates_removed"] >= 1
    assert report["outliers_removed"] >= 1
    assert len(cleaned_df) > 0
    assert cleaned_df["selling_price"].min() > 0
    assert cleaned_df["km_driven"].max() <= 500_000
    assert not cleaned_df[["mileage_kmpl", "engine_cc", "max_power_bhp", "seats"]].isna().any().any()
    assert (cleaned_df["brand"] == cleaned_df["brand"].str.strip()).all()


def test_engineer_features_produces_all_model_columns() -> None:
    raw_df = generate_car_dataset(n_samples=60, seed=11)
    cleaned_df, _ = clean_car_dataframe(raw_df, is_training=True)
    featured_df = engineer_features(cleaned_df)
    model_df = select_model_features(featured_df)

    assert list(model_df.columns) == MODEL_INPUT_FEATURES
    assert (featured_df["car_age"] >= 0).all()
    assert (featured_df["km_per_year"] > 0).all()
    assert (featured_df["power_to_cc_ratio"] > 0).all()
    assert set(featured_df["brand_tier"].unique()).issubset({"economy", "midrange", "premium"})


def test_trained_model_predicts_reasonable_price_and_respects_age_direction() -> None:
    if not MODEL_PATH.exists():
        pytest.skip("Trained model artifact not present")

    pipeline = load_model()
    newer_car = CarSpecs(
        brand="Maruti Suzuki",
        model="Swift",
        year=2023,
        km_driven=18000,
        fuel_type="Petrol",
        seller_type="Individual",
        transmission="Manual",
        owner="First Owner",
        mileage_kmpl=22.38,
        engine_cc=1197.0,
        max_power_bhp=88.5,
        seats=5,
    )
    older_car = CarSpecs(
        brand="Maruti Suzuki",
        model="Swift",
        year=2015,
        km_driven=95000,
        fuel_type="Petrol",
        seller_type="Individual",
        transmission="Manual",
        owner="Third Owner",
        mileage_kmpl=22.38,
        engine_cc=1197.0,
        max_power_bhp=88.5,
        seats=5,
    )

    newer_pred = predict_price(newer_car, pipeline=pipeline)
    older_pred = predict_price(older_car, pipeline=pipeline)

    assert newer_pred["predicted_price_lakhs"] > older_pred["predicted_price_lakhs"]
    assert newer_pred["estimated_range_lakhs"][0] <= newer_pred["predicted_price_lakhs"]
    assert newer_pred["estimated_range_lakhs"][1] >= newer_pred["predicted_price_lakhs"]

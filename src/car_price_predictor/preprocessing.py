"""Pandas data cleaning and preprocessing utilities for automotive pricing data."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from car_price_predictor.config import CURRENT_YEAR, TARGET_COLUMN

STRING_COLUMNS = [
    "car_name",
    "brand",
    "model",
    "fuel_type",
    "seller_type",
    "transmission",
    "owner",
]

SPEC_COLUMN_ALIASES = {
    "mileage": "mileage_kmpl",
    "engine": "engine_cc",
    "max_power": "max_power_bhp",
}

DEFAULT_IMPUTE_VALUES = {
    "mileage_kmpl": 19.0,
    "engine_cc": 1197.0,
    "max_power_bhp": 88.5,
    "seats": 5.0,
}


def extract_numeric(series: pd.Series) -> pd.Series:
    """Parse numeric values from strings containing units (e.g. '18.6 kmpl', '1197 CC')."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    extracted = series.astype(str).str.extract(r"(-?\d+(?:\.\d+)?)", expand=False)
    return pd.to_numeric(extracted, errors="coerce")


def _normalize_spec_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure parsed numeric spec columns exist regardless of raw or clean column names."""
    for raw_col, clean_col in SPEC_COLUMN_ALIASES.items():
        if clean_col in df.columns:
            df[clean_col] = extract_numeric(df[clean_col])
        elif raw_col in df.columns:
            df[clean_col] = extract_numeric(df[raw_col])
        else:
            df[clean_col] = np.nan
    return df


def _impute_numeric_by_model(df: pd.DataFrame, column: str) -> int:
    """Impute missing values using model-level median, then global median, then fallback."""
    missing_before = int(df[column].isna().sum())
    if missing_before == 0:
        return 0

    if "model" in df.columns and len(df) > 1:
        model_medians = df.groupby("model")[column].transform("median")
        df[column] = df[column].fillna(model_medians)

    global_median = df[column].median()
    fallback = DEFAULT_IMPUTE_VALUES[column] if pd.isna(global_median) else float(global_median)
    df[column] = df[column].fillna(fallback)
    return missing_before


def clean_car_dataframe(
    raw_df: pd.DataFrame,
    is_training: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and standardize raw automotive pricing records using Pandas.

    Args:
        raw_df: Input DataFrame containing raw vehicle attributes.
        is_training: Whether to apply training-time deduplication and target/outlier filtering.

    Returns:
        Tuple of (cleaned DataFrame, cleaning summary report dictionary).
    """
    df = raw_df.copy()
    initial_rows = len(df)

    # 1. Standardize text columns
    for col in STRING_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()

    if "car_name" not in df.columns and {"brand", "model"}.issubset(df.columns):
        df["car_name"] = df["brand"].fillna("") + " " + df["model"].fillna("")

    # 2. Remove exact duplicate listings during training
    duplicates_removed = 0
    if is_training:
        before_dedup = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before_dedup - len(df)

    # 3. Parse numeric vehicle specification columns
    df = _normalize_spec_columns(df)

    for num_col in ["year", "km_driven", "seats"]:
        if num_col in df.columns:
            df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
        else:
            df[num_col] = np.nan

    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")

    # 4. Filter invalid / outlier records in training data
    outliers_removed = 0
    if is_training:
        valid_mask = (
            df["year"].between(1995, CURRENT_YEAR + 1)
            & df["km_driven"].between(100, 500_000)
        )
        if TARGET_COLUMN in df.columns:
            valid_mask = valid_mask & df[TARGET_COLUMN].between(0.3, 150.0)
        outliers_removed = int((~valid_mask).sum())
        df = df.loc[valid_mask].reset_index(drop=True)

    # 5. Impute missing numeric and categorical values
    imputed_counts: dict[str, int] = {}
    for col in ["mileage_kmpl", "engine_cc", "max_power_bhp", "seats"]:
        imputed_counts[col] = _impute_numeric_by_model(df, col)

    for cat_col in ["brand", "model", "fuel_type", "seller_type", "transmission", "owner"]:
        if cat_col in df.columns and df[cat_col].isna().any():
            mode_series = df[cat_col].dropna().mode()
            fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
            df[cat_col] = df[cat_col].fillna(fill_val)

    df["year"] = df["year"].astype(int)
    df["km_driven"] = df["km_driven"].astype(int)
    df["seats"] = df["seats"].round().astype(int)

    report = {
        "initial_rows": initial_rows,
        "duplicates_removed": duplicates_removed,
        "outliers_removed": outliers_removed,
        "final_rows": len(df),
        "imputed_values": imputed_counts,
    }
    return df, report

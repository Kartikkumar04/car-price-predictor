"""Feature engineering transformations shared between training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd

from car_price_predictor.config import (
    BRAND_TIERS,
    CATEGORICAL_FEATURES,
    CURRENT_YEAR,
    NUMERIC_FEATURES,
    OWNER_RANK_MAP,
)

MODEL_INPUT_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific automotive features from cleaned car records.

    Engineered features:
        - car_age: Vehicle age relative to CURRENT_YEAR.
        - km_per_year: Average annual usage intensity (km_driven / max(car_age, 1)).
        - power_to_cc_ratio: Specific power output (max_power_bhp / engine_cc).
        - owner_rank: Ordinal encoding of ownership history.
        - brand_tier: Economy, midrange, or premium market segment.
        - log_km_driven: Log-transformed odometer reading to reduce right-skew.
    """
    featured = df.copy()

    featured["car_age"] = (CURRENT_YEAR - featured["year"]).clip(lower=0)
    featured["km_per_year"] = featured["km_driven"] / featured["car_age"].clip(lower=1)
    featured["power_to_cc_ratio"] = featured["max_power_bhp"] / featured["engine_cc"].clip(lower=1)
    featured["owner_rank"] = featured["owner"].map(OWNER_RANK_MAP).fillna(2).astype(int)
    featured["brand_tier"] = featured["brand"].map(BRAND_TIERS).fillna("midrange")
    featured["log_km_driven"] = np.log1p(featured["km_driven"].clip(lower=0))

    return featured


def select_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return only the ordered feature columns expected by the Scikit-Learn pipeline."""
    return df[MODEL_INPUT_FEATURES].copy()

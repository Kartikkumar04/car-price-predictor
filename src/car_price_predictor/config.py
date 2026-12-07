"""Configuration constants, file paths, and feature definitions."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "cars_raw.csv"
CLEANED_DATA_PATH = DATA_DIR / "cars_cleaned.csv"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "car_price_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"
METADATA_PATH = MODELS_DIR / "metadata.json"

CURRENT_YEAR = 2026
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "selling_price"

NUMERIC_FEATURES = [
    "year",
    "km_driven",
    "mileage_kmpl",
    "engine_cc",
    "max_power_bhp",
    "seats",
    "car_age",
    "km_per_year",
    "power_to_cc_ratio",
    "owner_rank",
    "log_km_driven",
]

CATEGORICAL_FEATURES = [
    "brand",
    "model",
    "fuel_type",
    "seller_type",
    "transmission",
    "brand_tier",
]

BRAND_TIERS = {
    "Maruti Suzuki": "economy",
    "Renault": "economy",
    "Hyundai": "midrange",
    "Tata": "midrange",
    "Honda": "midrange",
    "Mahindra": "midrange",
    "Kia": "midrange",
    "Volkswagen": "midrange",
    "Skoda": "premium",
    "Toyota": "premium",
    "MG": "premium",
}

OWNER_RANK_MAP = {
    "First Owner": 1,
    "Second Owner": 2,
    "Third Owner": 3,
    "Fourth & Above Owner": 4,
    "Test Drive Car": 0,
}

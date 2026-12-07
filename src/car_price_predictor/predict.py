"""Inference API and CLI for estimating used car resale prices."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from car_price_predictor.config import METADATA_PATH, METRICS_PATH, MODEL_PATH
from car_price_predictor.features import engineer_features, select_model_features
from car_price_predictor.preprocessing import clean_car_dataframe


@dataclass
class CarSpecs:
    """Input attributes describing a single vehicle for price estimation."""

    brand: str
    model: str
    year: int
    km_driven: int
    fuel_type: str
    seller_type: str
    transmission: str
    owner: str
    mileage_kmpl: float
    engine_cc: float
    max_power_bhp: float
    seats: int = 5


def load_model(model_path: Path = MODEL_PATH) -> Any:
    """Load the persisted Scikit-Learn prediction pipeline."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at {model_path}. Run training first."
        )
    return joblib.load(model_path)


def load_json_artifact(path: Path) -> dict[str, Any]:
    """Read a JSON artifact file produced during training."""
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found at {path}. Run training first.")
    return json.loads(path.read_text(encoding="utf-8"))


def predict_price(
    specs: CarSpecs | dict[str, Any],
    pipeline: Any | None = None,
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    """Estimate car resale price (in INR Lakhs) along with a confidence band."""
    if pipeline is None:
        pipeline = load_model(model_path)

    payload = asdict(specs) if isinstance(specs, CarSpecs) else dict(specs)
    raw_df = pd.DataFrame([payload])
    cleaned_df, _ = clean_car_dataframe(raw_df, is_training=False)
    featured_df = engineer_features(cleaned_df)
    X_input = select_model_features(featured_df)

    predicted_lakhs = max(0.35, float(pipeline.predict(X_input)[0]))
    low_estimate = max(0.30, round(predicted_lakhs * 0.93, 2))
    high_estimate = round(predicted_lakhs * 1.07, 2)

    return {
        "predicted_price_lakhs": round(predicted_lakhs, 2),
        "predicted_price_inr": int(round(predicted_lakhs * 100_000)),
        "estimated_range_lakhs": [low_estimate, high_estimate],
        "engineered_features": {
            "car_age": int(featured_df["car_age"].iloc[0]),
            "km_per_year": round(float(featured_df["km_per_year"].iloc[0]), 1),
            "power_to_cc_ratio": round(float(featured_df["power_to_cc_ratio"].iloc[0]), 4),
            "brand_tier": str(featured_df["brand_tier"].iloc[0]),
        },
    }


def _resolve_model_defaults(brand: str, model: str) -> dict[str, Any]:
    """Look up typical vehicle specifications from saved metadata if available."""
    fallback = {"mileage_kmpl": 19.0, "engine_cc": 1197.0, "max_power_bhp": 88.5, "seats": 5}
    if not METADATA_PATH.exists():
        return fallback
    metadata = load_json_artifact(METADATA_PATH)
    return metadata.get("brands", {}).get(brand, {}).get(model, fallback)


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict used car resale price in INR Lakhs.")
    parser.add_argument("--brand", required=True, help="Vehicle brand (e.g., 'Maruti Suzuki')")
    parser.add_argument("--model", required=True, help="Vehicle model (e.g., 'Swift')")
    parser.add_argument("--year", type=int, required=True, help="Manufacturing year")
    parser.add_argument("--km-driven", type=int, required=True, help="Odometer reading in km")
    parser.add_argument("--fuel-type", default="Petrol", help="Fuel type (Petrol/Diesel/CNG)")
    parser.add_argument("--seller-type", default="Individual", help="Seller type")
    parser.add_argument("--transmission", default="Manual", help="Transmission (Manual/Automatic)")
    parser.add_argument("--owner", default="First Owner", help="Ownership category")
    parser.add_argument("--mileage", type=float, default=None, help="Mileage in kmpl")
    parser.add_argument("--engine", type=float, default=None, help="Engine displacement in CC")
    parser.add_argument("--power", type=float, default=None, help="Max power in bhp")
    parser.add_argument("--seats", type=int, default=None, help="Seating capacity")

    args = parser.parse_args()
    defaults = _resolve_model_defaults(args.brand, args.model)
    specs = CarSpecs(
        brand=args.brand,
        model=args.model,
        year=args.year,
        km_driven=args.km_driven,
        fuel_type=args.fuel_type,
        seller_type=args.seller_type,
        transmission=args.transmission,
        owner=args.owner,
        mileage_kmpl=float(args.mileage if args.mileage is not None else defaults["mileage_kmpl"]),
        engine_cc=float(args.engine if args.engine is not None else defaults["engine_cc"]),
        max_power_bhp=float(args.power if args.power is not None else defaults["max_power_bhp"]),
        seats=int(args.seats if args.seats is not None else defaults["seats"]),
    )
    result = predict_price(specs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Generate a realistic automotive pricing dataset with real-world imperfections.

The generated dataset mirrors Indian used-car marketplace records (prices in INR
Lakhs) and intentionally includes missing values, formatted unit strings,
whitespace inconsistencies, and a small number of duplicate/outlier rows so the
Pandas preprocessing pipeline exercises realistic cleaning logic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from car_price_predictor.config import CURRENT_YEAR, DATA_DIR, RANDOM_STATE, RAW_DATA_PATH

# Catalog of representative models: (brand, model, base_new_price_lakhs, engine_cc, max_power_bhp, mileage_kmpl, seats, fuels, transmissions)
CAR_CATALOG = [
    ("Maruti Suzuki", "Alto 800", 4.2, 796, 47.3, 22.05, 5, ["Petrol", "CNG"], ["Manual"]),
    ("Maruti Suzuki", "Wagon R", 6.2, 1197, 88.5, 24.35, 5, ["Petrol", "CNG"], ["Manual", "Automatic"]),
    ("Maruti Suzuki", "Swift", 7.8, 1197, 88.5, 22.38, 5, ["Petrol", "CNG"], ["Manual", "Automatic"]),
    ("Maruti Suzuki", "Baleno", 8.5, 1197, 88.5, 22.35, 5, ["Petrol", "CNG"], ["Manual", "Automatic"]),
    ("Maruti Suzuki", "Dzire", 8.2, 1197, 88.5, 22.41, 5, ["Petrol", "CNG"], ["Manual", "Automatic"]),
    ("Maruti Suzuki", "Brezza", 11.2, 1462, 101.6, 19.80, 5, ["Petrol", "CNG"], ["Manual", "Automatic"]),
    ("Maruti Suzuki", "Ertiga", 11.5, 1462, 101.6, 20.51, 7, ["Petrol", "CNG"], ["Manual", "Automatic"]),
    ("Hyundai", "Grand i10 Nios", 7.2, 1197, 81.8, 20.70, 5, ["Petrol", "CNG", "Diesel"], ["Manual", "Automatic"]),
    ("Hyundai", "i20", 9.2, 1197, 81.8, 20.35, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Hyundai", "Venue", 10.8, 1197, 82.0, 17.52, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Hyundai", "Creta", 15.5, 1497, 113.4, 17.40, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Hyundai", "Verna", 14.2, 1497, 113.4, 18.60, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Tata", "Tiago", 6.8, 1199, 84.8, 20.09, 5, ["Petrol", "CNG"], ["Manual", "Automatic"]),
    ("Tata", "Altroz", 8.4, 1199, 86.8, 19.33, 5, ["Petrol", "Diesel", "CNG"], ["Manual", "Automatic"]),
    ("Tata", "Punch", 8.2, 1199, 86.6, 20.09, 5, ["Petrol", "CNG"], ["Manual", "Automatic"]),
    ("Tata", "Nexon", 11.8, 1199, 118.3, 17.44, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Tata", "Harrier", 19.5, 1956, 167.6, 16.80, 5, ["Diesel"], ["Manual", "Automatic"]),
    ("Mahindra", "Bolero", 10.5, 1493, 74.9, 16.00, 7, ["Diesel"], ["Manual"]),
    ("Mahindra", "XUV300", 11.4, 1497, 115.0, 18.24, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Mahindra", "Scorpio-N", 18.2, 2198, 172.4, 15.40, 7, ["Diesel", "Petrol"], ["Manual", "Automatic"]),
    ("Mahindra", "Thar", 15.8, 2184, 130.0, 15.20, 4, ["Diesel", "Petrol"], ["Manual", "Automatic"]),
    ("Mahindra", "XUV700", 21.5, 2198, 182.3, 16.00, 7, ["Diesel", "Petrol"], ["Manual", "Automatic"]),
    ("Honda", "Amaze", 8.8, 1199, 88.5, 18.60, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Honda", "City", 14.6, 1498, 119.3, 17.80, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Toyota", "Glanza", 8.6, 1197, 88.5, 22.35, 5, ["Petrol", "CNG"], ["Manual", "Automatic"]),
    ("Toyota", "Innova Crysta", 23.5, 2393, 148.0, 13.68, 7, ["Diesel", "Petrol"], ["Manual", "Automatic"]),
    ("Toyota", "Fortuner", 38.5, 2755, 201.1, 10.01, 7, ["Diesel", "Petrol"], ["Manual", "Automatic"]),
    ("Kia", "Sonet", 11.0, 1197, 81.8, 18.40, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Kia", "Seltos", 15.8, 1497, 113.4, 17.00, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Volkswagen", "Polo", 8.9, 999, 108.6, 18.24, 5, ["Petrol"], ["Manual", "Automatic"]),
    ("Volkswagen", "Virtus", 15.2, 999, 113.9, 19.40, 5, ["Petrol"], ["Manual", "Automatic"]),
    ("Skoda", "Kushaq", 15.6, 999, 113.9, 19.20, 5, ["Petrol"], ["Manual", "Automatic"]),
    ("Skoda", "Octavia", 27.5, 1984, 187.7, 15.81, 5, ["Petrol"], ["Automatic"]),
    ("MG", "Hector", 18.8, 1451, 141.0, 13.79, 5, ["Petrol", "Diesel"], ["Manual", "Automatic"]),
    ("Renault", "Kwid", 5.6, 999, 67.0, 21.70, 5, ["Petrol"], ["Manual", "Automatic"]),
]

SELLER_TYPES = ["Individual", "Dealer", "Trustmark Dealer"]
SELLER_WEIGHTS = [0.62, 0.28, 0.10]

OWNERS = ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner"]


def generate_car_dataset(n_samples: int = 1600, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a synthetic yet domain-faithful used car dataset."""
    rng = np.random.default_rng(seed)
    records = []

    for _ in range(n_samples):
        (
            brand,
            model,
            base_price,
            engine_cc,
            max_power_bhp,
            mileage_kmpl,
            seats,
            fuels,
            transmissions,
        ) = CAR_CATALOG[int(rng.integers(0, len(CAR_CATALOG)))]

        year = int(rng.integers(2011, CURRENT_YEAR + 1))
        age = max(0, CURRENT_YEAR - year)

        fuel_type = str(rng.choice(fuels))
        transmission = str(rng.choice(transmissions))
        seller_type = str(rng.choice(SELLER_TYPES, p=SELLER_WEIGHTS))

        # Older vehicles correlate with higher ownership count and mileage driven
        if age <= 2:
            owner = str(rng.choice(OWNERS[:2], p=[0.90, 0.10]))
        elif age <= 6:
            owner = str(rng.choice(OWNERS[:3], p=[0.68, 0.26, 0.06]))
        else:
            owner = str(rng.choice(OWNERS, p=[0.35, 0.40, 0.18, 0.07]))

        annual_km = rng.normal(loc=10500, scale=3800)
        annual_km = float(np.clip(annual_km, 2500, 26000))
        km_driven = int(np.clip(annual_km * max(age, 0.6) + rng.normal(0, 3000), 1200, 240000))

        # Slight realistic variation per trim
        trim_engine = int(round(engine_cc * rng.uniform(0.96, 1.04)))
        trim_power = round(max_power_bhp * rng.uniform(0.95, 1.06), 1)
        fuel_mileage_factor = {"Petrol": 1.0, "Diesel": 1.14, "CNG": 1.28}[fuel_type]
        trim_mileage = round(mileage_kmpl * fuel_mileage_factor * rng.uniform(0.94, 1.06), 2)

        # Price valuation model (INR Lakhs)
        depreciation = 0.87 ** age if age > 0 else 0.96
        km_penalty = max(0.55, 1.0 - (km_driven / 320000.0))
        fuel_premium = {"Petrol": 1.0, "Diesel": 1.09, "CNG": 0.96}[fuel_type]
        trans_premium = 1.11 if transmission == "Automatic" else 1.0
        owner_factor = {
            "First Owner": 1.0,
            "Second Owner": 0.88,
            "Third Owner": 0.76,
            "Fourth & Above Owner": 0.65,
        }[owner]
        seller_factor = {"Individual": 0.97, "Dealer": 1.02, "Trustmark Dealer": 1.06}[seller_type]
        brand_resale = 1.07 if brand in {"Toyota", "Maruti Suzuki", "Honda", "Hyundai"} else 0.97

        noise = rng.normal(1.0, 0.045)
        selling_price = (
            base_price
            * depreciation
            * km_penalty
            * fuel_premium
            * trans_premium
            * owner_factor
            * seller_factor
            * brand_resale
            * noise
        )
        selling_price = round(float(np.clip(selling_price, 0.85, 48.0)), 2)

        # Format some numeric fields with realistic unit strings as seen in scraped datasets
        mileage_str = f"{trim_mileage} km/kg" if fuel_type == "CNG" else f"{trim_mileage} kmpl"
        engine_str = f"{trim_engine} CC"
        power_str = f"{trim_power} bhp"

        records.append(
            {
                "car_name": f"{brand} {model}",
                "brand": f" {brand} " if rng.random() < 0.05 else brand,
                "model": model,
                "year": year,
                "selling_price": selling_price,
                "km_driven": km_driven,
                "fuel_type": fuel_type,
                "seller_type": seller_type,
                "transmission": transmission,
                "owner": owner,
                "mileage": mileage_str,
                "engine": engine_str,
                "max_power": power_str,
                "seats": float(seats),
            }
        )

    df = pd.DataFrame(records)

    # Inject controlled missing values (~2-3%) to exercise Pandas imputation
    for col, frac in [("mileage", 0.025), ("engine", 0.02), ("max_power", 0.02), ("seats", 0.015)]:
        mask = rng.random(len(df)) < frac
        df.loc[mask, col] = np.nan

    # Inject a few duplicate rows and noisy outlier rows to verify cleaning
    duplicates = df.sample(n=18, random_state=seed)
    outliers = pd.DataFrame(
        [
            {
                "car_name": "Maruti Suzuki Swift",
                "brand": "Maruti Suzuki",
                "model": "Swift",
                "year": 2018,
                "selling_price": -1.5,
                "km_driven": 45000,
                "fuel_type": "Petrol",
                "seller_type": "Individual",
                "transmission": "Manual",
                "owner": "First Owner",
                "mileage": "22.0 kmpl",
                "engine": "1197 CC",
                "max_power": "88.5 bhp",
                "seats": 5.0,
            },
            {
                "car_name": "Hyundai i20",
                "brand": "Hyundai",
                "model": "i20",
                "year": 2019,
                "selling_price": 6.8,
                "km_driven": 950000,
                "fuel_type": "Petrol",
                "seller_type": "Dealer",
                "transmission": "Manual",
                "owner": "Second Owner",
                "mileage": "20.3 kmpl",
                "engine": "1197 CC",
                "max_power": "81.8 bhp",
                "seats": 5.0,
            },
        ]
    )

    df = pd.concat([df, duplicates, outliers], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_car_dataset()
    df.to_csv(RAW_DATA_PATH, index=False)
    print(f"Saved raw dataset to {RAW_DATA_PATH} ({len(df)} rows, {df.shape[1]} columns)")


if __name__ == "__main__":
    main()

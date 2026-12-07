# Machine Learning Car Price Predictor

An end-to-end machine learning application that preprocesses automotive pricing data with **Pandas**, engineers domain-specific vehicle features, benchmarks multiple **Scikit-Learn** regression pipelines, and serves interactive valuations through a **Streamlit** web interface and CLI.

## Project Structure

```text
car-price-predictor/
├── .streamlit/config.toml              # Dual-mode light/dark dashboard theme
├── data/
│   ├── generate_dataset.py             # Automotive dataset generator (with realistic noise/units)
│   ├── cars_raw.csv                    # Raw dataset (1,620 rows)
│   └── cars_cleaned.csv                # Cleaned dataset after Pandas preprocessing
├── models/
│   ├── car_price_pipeline.joblib       # Persisted best Scikit-Learn Pipeline
│   ├── metrics.json                    # Model comparison, CV scores, & permutation importances
│   └── metadata.json                   # Brand/model catalog & default vehicle specs
├── src/car_price_predictor/
│   ├── config.py                       # Paths, feature lists, & domain mappings
│   ├── preprocessing.py                # Unit parsing, deduplication, outlier filtering, imputation
│   ├── features.py                     # Shared feature engineering (car_age, km_per_year, etc.)
│   ├── train.py                        # ColumnTransformer + multi-model benchmarking & persistence
│   └── predict.py                      # Inference API & CLI predictor
├── tests/
│   ├── test_core_pipeline.py           # Unit & integration tests for Pandas + Scikit-Learn pipeline
│   └── test_streamlit_app.py           # Headless Streamlit AppTest UI verification
├── app.py                              # Interactive Streamlit dashboard
├── pyproject.toml
└── requirements.txt
```

## Key Features

- **Pandas Data Preprocessing (`preprocessing.py`)**:
  - Parses numeric values from unit-formatted strings (`kmpl`, `km/kg`, `CC`, `bhp`).
  - Strips whitespace, removes duplicate listings, filters invalid prices/odometer outliers, and imputes missing specs using model-level medians.
- **Feature Engineering (`features.py`)**:
  - `car_age`: Vehicle age relative to current year.
  - `km_per_year`: Average annual usage intensity.
  - `power_to_cc_ratio`: Specific engine output (`max_power_bhp / engine_cc`).
  - `owner_rank`: Ordinal ownership encoding.
  - `brand_tier`: Economy / midrange / premium segment classification.
  - `log_km_driven`: Log-transformed odometer reading.
- **Scikit-Learn Benchmarking (`train.py`)**:
  - Evaluates **Gradient Boosting**, **Extra Trees**, **Random Forest**, **Ridge Regression**, and **Linear Regression** using a unified `ColumnTransformer` (`StandardScaler` + `OneHotEncoder`) and 5-fold cross-validation.
  - Best model (**Gradient Boosting**): **Test R² = 0.9798**, **RMSE = 0.6487 Lakhs**, **MAE = 0.4073 Lakhs**.
- **Interactive Streamlit App (`app.py`)**:
  - **Price estimator**: Real-time resale valuation, fair market range, 5-year depreciation curve, and comparable market listings.
  - **Model benchmarks**: Regressor comparison charts, permutation feature importances, and actual-vs-predicted diagnostics.
  - **Dataset explorer**: Cleaning pipeline stats and interactive brand/fuel filtering.

## Quickstart

```powershell
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 2. Generate dataset and train models
python data\generate_dataset.py
python -m car_price_predictor.train

# 3. Run unit & UI tests
pytest

# 4. Predict via CLI
python -m car_price_predictor.predict --brand "Maruti Suzuki" --model "Swift" --year 2021 --km-driven 35000

# 5. Launch Streamlit web app
streamlit run app.py
```

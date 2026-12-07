"""Interactive Streamlit web application for the Machine Learning Car Price Predictor."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from car_price_predictor.config import (  # noqa: E402
    CLEANED_DATA_PATH,
    CURRENT_YEAR,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_PATH,
)
from car_price_predictor.predict import (  # noqa: E402
    CarSpecs,
    load_json_artifact,
    load_model,
    predict_price,
)

st.set_page_config(
    page_title="Car price predictor",
    page_icon=":material/directions_car:",
    layout="wide",
)


@st.cache_resource
def get_pipeline():
    return load_model(MODEL_PATH)


@st.cache_data
def get_metadata() -> dict:
    return load_json_artifact(METADATA_PATH)


@st.cache_data
def get_metrics() -> dict:
    return load_json_artifact(METRICS_PATH)


@st.cache_data
def get_cleaned_dataset() -> pd.DataFrame:
    return pd.read_csv(CLEANED_DATA_PATH)


def _apply_model_defaults(metadata: dict, brand: str, model_name: str) -> None:
    """Sync technical spec inputs in session state when the selected model changes."""
    spec = metadata["brands"][brand][model_name]
    st.session_state["engine_cc"] = int(spec["engine_cc"])
    st.session_state["max_power_bhp"] = float(spec["max_power_bhp"])
    st.session_state["mileage_kmpl"] = float(spec["mileage_kmpl"])
    st.session_state["seats"] = int(spec["seats"])
    if st.session_state.get("fuel_type") not in spec["fuel_types"]:
        st.session_state["fuel_type"] = spec["fuel_types"][0]
    if st.session_state.get("transmission") not in spec["transmissions"]:
        st.session_state["transmission"] = spec["transmissions"][0]


def _on_brand_change(metadata: dict) -> None:
    brand = st.session_state["brand"]
    available_models = list(metadata["brands"][brand].keys())
    st.session_state["model_name"] = available_models[0]
    _apply_model_defaults(metadata, brand, available_models[0])


def _on_model_change(metadata: dict) -> None:
    brand = st.session_state["brand"]
    model_name = st.session_state["model_name"]
    _apply_model_defaults(metadata, brand, model_name)


def _init_session_state(metadata: dict) -> None:
    brands = list(metadata["brands"].keys())
    default_brand = "Maruti Suzuki" if "Maruti Suzuki" in brands else brands[0]
    models = list(metadata["brands"][default_brand].keys())
    default_model = "Swift" if "Swift" in models else models[0]
    default_spec = metadata["brands"][default_brand][default_model]

    st.session_state.setdefault("brand", default_brand)
    if st.session_state["brand"] not in metadata["brands"]:
        st.session_state["brand"] = default_brand

    valid_models = list(metadata["brands"][st.session_state["brand"]].keys())
    if "model_name" not in st.session_state or st.session_state["model_name"] not in valid_models:
        st.session_state["model_name"] = default_model if default_model in valid_models else valid_models[0]

    st.session_state.setdefault("year", 2021)
    st.session_state.setdefault("km_driven", 35000)
    st.session_state.setdefault("fuel_type", default_spec["fuel_types"][0])
    st.session_state.setdefault("transmission", default_spec["transmissions"][0])
    st.session_state.setdefault("seller_type", "Individual")
    st.session_state.setdefault("owner", "First Owner")
    st.session_state.setdefault("engine_cc", int(default_spec["engine_cc"]))
    st.session_state.setdefault("max_power_bhp", float(default_spec["max_power_bhp"]))
    st.session_state.setdefault("mileage_kmpl", float(default_spec["mileage_kmpl"]))
    st.session_state.setdefault("seats", int(default_spec["seats"]))


def _build_depreciation_curve(specs: CarSpecs, pipeline) -> pd.DataFrame:
    """Forecast estimated resale value across the next 5 years of ownership."""
    rows = []
    for offset in range(6):
        projected_specs = CarSpecs(
            brand=specs.brand,
            model=specs.model,
            year=max(2005, specs.year - offset),
            km_driven=min(250_000, specs.km_driven + offset * 10_000),
            fuel_type=specs.fuel_type,
            seller_type=specs.seller_type,
            transmission=specs.transmission,
            owner=specs.owner,
            mileage_kmpl=specs.mileage_kmpl,
            engine_cc=specs.engine_cc,
            max_power_bhp=specs.max_power_bhp,
            seats=specs.seats,
        )
        pred = predict_price(projected_specs, pipeline=pipeline)
        rows.append(
            {
                "projection_year": str(CURRENT_YEAR + offset),
                "estimated_lakhs": pred["predicted_price_lakhs"],
                "low_lakhs": pred["estimated_range_lakhs"][0],
                "high_lakhs": pred["estimated_range_lakhs"][1],
            }
        )
    return pd.DataFrame(rows)


def main_header(metrics: dict) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        with st.container(gap=None):
            st.title(
                "Car price predictor",
                icon=":material/directions_car:",
                anchor=False,
            )
            st.caption(
                f"End-to-end Pandas preprocessing & Scikit-Learn ({metrics['best_model']}) "
                f"valuation pipeline · Test R² {metrics['best_metrics']['r2']:.3f}"
            )


if not (MODEL_PATH.exists() and METADATA_PATH.exists() and METRICS_PATH.exists()):
    st.error(
        "Trained model artifacts were not found. Run `python -m car_price_predictor.train` first.",
        icon=":material/error:",
    )
    st.stop()

pipeline = get_pipeline()
metadata = get_metadata()
metrics = get_metrics()
cleaned_df = get_cleaned_dataset()

_init_session_state(metadata)
main_header(metrics)

tab_predict, tab_benchmarks, tab_data = st.tabs(
    [
        ":material/calculate: Price estimator",
        ":material/analytics: Model benchmarks",
        ":material/table_chart: Dataset explorer",
    ],
    on_change="rerun",
)

if tab_predict.open:
    with tab_predict:
        left_col, right_col = st.columns([1.05, 1.35], gap="large")

        with left_col:
            with st.container(border=True):
                st.subheader("Vehicle profile", anchor=False)

                brand = st.selectbox(
                    "Brand",
                    options=list(metadata["brands"].keys()),
                    key="brand",
                    on_change=_on_brand_change,
                    args=(metadata,),
                )
                brand_models = list(metadata["brands"][brand].keys())
                model_name = st.selectbox(
                    "Model",
                    options=brand_models,
                    key="model_name",
                    on_change=_on_model_change,
                    args=(metadata,),
                )
                model_spec = metadata["brands"][brand][model_name]

                col_year, col_km = st.columns(2)
                with col_year:
                    min_year, max_year = metadata["year_range"]
                    year = st.slider(
                        "Manufacturing year",
                        min_value=min_year,
                        max_value=max_year,
                        key="year",
                    )
                with col_km:
                    km_driven = st.number_input(
                        "Kilometers driven",
                        min_value=500,
                        max_value=350_000,
                        step=2500,
                        key="km_driven",
                    )

                fuel_options = model_spec["fuel_types"]
                if st.session_state["fuel_type"] not in fuel_options:
                    st.session_state["fuel_type"] = fuel_options[0]
                if len(fuel_options) >= 2:
                    fuel_type = st.segmented_control(
                        "Fuel type",
                        options=fuel_options,
                        required=True,
                        key="fuel_type",
                    )
                else:
                    fuel_type = st.selectbox(
                        "Fuel type",
                        options=fuel_options,
                        key="fuel_type",
                    )

                trans_options = model_spec["transmissions"]
                if st.session_state["transmission"] not in trans_options:
                    st.session_state["transmission"] = trans_options[0]
                if len(trans_options) >= 2:
                    transmission = st.segmented_control(
                        "Transmission",
                        options=trans_options,
                        required=True,
                        key="transmission",
                    )
                else:
                    transmission = st.selectbox(
                        "Transmission",
                        options=trans_options,
                        key="transmission",
                    )

                seller_type = st.segmented_control(
                    "Seller type",
                    options=metadata["seller_types"],
                    required=True,
                    key="seller_type",
                )
                owner = st.selectbox(
                    "Ownership history",
                    options=metadata["owners"],
                    key="owner",
                )

                with st.expander("Technical specifications (auto-filled per model)"):
                    spec_col1, spec_col2 = st.columns(2)
                    with spec_col1:
                        engine_cc = st.number_input(
                            "Engine displacement (CC)",
                            min_value=600,
                            max_value=5000,
                            step=50,
                            key="engine_cc",
                        )
                        mileage_kmpl = st.number_input(
                            "Mileage (kmpl / km per kg)",
                            min_value=5.0,
                            max_value=40.0,
                            step=0.5,
                            key="mileage_kmpl",
                        )
                    with spec_col2:
                        max_power_bhp = st.number_input(
                            "Max power (bhp)",
                            min_value=30.0,
                            max_value=450.0,
                            step=1.0,
                            key="max_power_bhp",
                        )
                        seats = st.number_input(
                            "Seats",
                            min_value=2,
                            max_value=9,
                            step=1,
                            key="seats",
                        )

        specs = CarSpecs(
            brand=brand,
            model=model_name,
            year=int(year),
            km_driven=int(km_driven),
            fuel_type=str(fuel_type),
            seller_type=str(seller_type),
            transmission=str(transmission),
            owner=str(owner),
            mileage_kmpl=float(mileage_kmpl),
            engine_cc=float(engine_cc),
            max_power_bhp=float(max_power_bhp),
            seats=int(seats),
        )
        prediction = predict_price(specs, pipeline=pipeline)
        pred_lakhs = prediction["predicted_price_lakhs"]
        low_lakhs, high_lakhs = prediction["estimated_range_lakhs"]
        model_median = float(model_spec["median_price"])
        delta_vs_median = pred_lakhs - model_median
        eng = prediction["engineered_features"]

        with right_col:
            with st.container(border=True):
                st.subheader(f"Estimated valuation: {brand} {model_name}", anchor=False)
                val_col1, val_col2, val_col3 = st.columns(3)
                val_col1.metric(
                    "Estimated resale price",
                    f"₹ {pred_lakhs:.2f} Lakhs",
                    delta=f"{delta_vs_median:+.2f} Lakhs vs. model median",
                    height="stretch",
                )
                val_col2.metric(
                    "Fair market band (±7%)",
                    f"₹ {low_lakhs:.2f} – {high_lakhs:.2f} L",
                    delta=f"Median: ₹ {model_median:.2f} L",
                    delta_color="off",
                    height="stretch",
                )
                val_col3.metric(
                    "Approximate INR value",
                    f"₹ {prediction['predicted_price_inr']:,}",
                    delta=f"{fuel_type} · {transmission}",
                    delta_color="off",
                    height="stretch",
                )

            with st.grid(4, gap="small"):
                st.metric(
                    "Vehicle age",
                    f"{eng['car_age']} yrs",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Usage intensity",
                    f"{eng['km_per_year']:,.0f} km/yr",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Power / CC",
                    f"{eng['power_to_cc_ratio']:.3f}",
                    border=True,
                    height="stretch",
                )
                st.metric(
                    "Brand tier",
                    eng["brand_tier"].title(),
                    border=True,
                    height="stretch",
                )

            with st.container(border=True):
                st.markdown("**5-year resale depreciation projection**")
                st.caption("Assumes +10,000 km driven per additional year of ownership.")
                proj_df = _build_depreciation_curve(specs, pipeline)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "dataset": {"source": proj_df},
                        "xAxis": {"type": "category", "name": "Year"},
                        "yAxis": {"type": "value", "name": "Price (₹ Lakhs)"},
                        "series": [
                            {
                                "type": "line",
                                "name": "Estimated price (Lakhs)",
                                "smooth": True,
                                "encode": {
                                    "x": "projection_year",
                                    "y": "estimated_lakhs",
                                    "tooltip": ["estimated_lakhs", "low_lakhs", "high_lakhs"],
                                },
                            }
                        ],
                    },
                    height=260,
                    alt=(
                        f"Projected resale price curve for {brand} {model_name} "
                        f"from {CURRENT_YEAR} to {CURRENT_YEAR + 5}"
                    ),
                )

            with st.container(border=True):
                st.markdown(f"**Comparable {brand} {model_name} listings in dataset**")
                comp_df = cleaned_df[
                    (cleaned_df["brand"] == brand) & (cleaned_df["model"] == model_name)
                ][
                    [
                        "year",
                        "selling_price",
                        "km_driven",
                        "fuel_type",
                        "transmission",
                        "owner",
                        "seller_type",
                    ]
                ].sort_values(by="year", ascending=False)
                st.dataframe(
                    comp_df.head(10),
                    hide_index=True,
                    column_config={
                        "year": st.column_config.NumberColumn("Year", format="%d"),
                        "selling_price": st.column_config.NumberColumn(
                            "Price (Lakhs)", format="₹ %.2f L"
                        ),
                        "km_driven": st.column_config.NumberColumn("Odometer (km)", format="%d km"),
                        "fuel_type": "Fuel",
                        "transmission": "Transmission",
                        "owner": "Owner",
                        "seller_type": "Seller",
                    },
                    alt=f"Comparable historical market listings for {brand} {model_name}",
                )

if tab_benchmarks.open:
    with tab_benchmarks:
        best = metrics["best_metrics"]
        with st.grid(4, gap="medium"):
            st.metric("Winning regressor", best["model"], border=True, height="stretch")
            st.metric("Test R² score", f"{best['r2']:.4f}", border=True, height="stretch")
            st.metric("Test RMSE", f"₹ {best['rmse_lakhs']:.3f} L", border=True, height="stretch")
            st.metric("Test MAE", f"₹ {best['mae_lakhs']:.3f} L", border=True, height="stretch")

        bench_df = pd.DataFrame(metrics["model_comparison"])
        col_bench, col_imp = st.columns(2, gap="large")

        with col_bench:
            with st.container(border=True):
                st.subheader("Regression model comparison", anchor=False)
                st.caption(
                    f"Evaluated on {metrics['test_rows']} held-out test records "
                    f"(trained on {metrics['train_rows']} records with 5-fold CV)."
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "dataset": {"source": bench_df},
                        "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 15}},
                        "yAxis": {"type": "value", "min": 0, "max": 1.05, "name": "R²"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Test R²",
                                "encode": {"x": "model", "y": "r2"},
                            },
                            {
                                "type": "bar",
                                "name": "5-Fold CV R²",
                                "encode": {"x": "model", "y": "cv_r2_mean"},
                            },
                        ],
                    },
                    height=300,
                    alt="Bar chart comparing Test R2 and 5-fold CV R2 across five Scikit-Learn regressors",
                )
                st.dataframe(
                    bench_df,
                    hide_index=True,
                    column_config={
                        "model": "Model",
                        "r2": st.column_config.NumberColumn("Test R²", format="%.4f"),
                        "rmse_lakhs": st.column_config.NumberColumn("RMSE (L)", format="%.4f"),
                        "mae_lakhs": st.column_config.NumberColumn("MAE (L)", format="%.4f"),
                        "mape_pct": st.column_config.NumberColumn("MAPE (%)", format="%.2f%%"),
                        "cv_r2_mean": st.column_config.NumberColumn("CV R² Mean", format="%.4f"),
                        "cv_r2_std": st.column_config.NumberColumn("CV R² Std", format="%.4f"),
                    },
                    alt="Benchmark metrics table comparing five Scikit-Learn regression models",
                )

        with col_imp:
            with st.container(border=True):
                st.subheader("Permutation feature importance", anchor=False)
                st.caption("Mean R² drop on held-out test split when each feature is shuffled.")
                imp_df = pd.DataFrame(metrics["feature_importance"]).sort_values(
                    by="importance_mean", ascending=True
                )
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "dataset": {"source": imp_df},
                        "grid": {"left": 135, "right": 24, "top": 20, "bottom": 30},
                        "xAxis": {"type": "value", "name": "Importance"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "Importance",
                                "encode": {"x": "importance_mean", "y": "feature"},
                            }
                        ],
                    },
                    height=max(320, 48 + 24 * len(imp_df)),
                    alt="Horizontal bar chart showing permutation feature importance led by car_age and max_power_bhp",
                )

        with st.container(border=True):
            st.subheader("Actual vs. predicted selling price (test split)", anchor=False)
            diag_df = pd.DataFrame(metrics["diagnostics_sample"])
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "item"},
                    "dataset": {"source": diag_df},
                    "xAxis": {"type": "value", "name": "Actual price (₹ Lakhs)"},
                    "yAxis": {"type": "value", "name": "Predicted price (₹ Lakhs)"},
                    "series": [
                        {
                            "type": "scatter",
                            "name": "Test sample",
                            "symbolSize": 8,
                            "encode": {
                                "x": "actual",
                                "y": "predicted",
                                "tooltip": ["car", "actual", "predicted"],
                            },
                        }
                    ],
                },
                height=340,
                alt="Scatter plot of actual versus predicted car selling prices on the test set",
            )

if tab_data.open:
    with tab_data:
        cleaning = metrics["cleaning_report"]
        with st.grid(4, gap="medium"):
            st.metric("Raw records", f"{cleaning['initial_rows']:,}", border=True, height="stretch")
            st.metric(
                "Duplicates removed",
                f"{cleaning['duplicates_removed']:,}",
                border=True,
                height="stretch",
            )
            st.metric(
                "Outliers filtered",
                f"{cleaning['outliers_removed']:,}",
                border=True,
                height="stretch",
            )
            st.metric("Clean records", f"{cleaning['final_rows']:,}", border=True, height="stretch")

        with st.container(horizontal=True, vertical_alignment="bottom"):
            selected_brands = st.multiselect(
                "Filter by brand",
                options=sorted(cleaned_df["brand"].unique().tolist()),
                placeholder="All brands",
                key="explore_brands",
            )
            selected_fuels = st.pills(
                "Fuel type",
                options=sorted(cleaned_df["fuel_type"].unique().tolist()),
                selection_mode="multi",
                key="explore_fuels",
            )

        filtered_df = cleaned_df.copy()
        if selected_brands:
            filtered_df = filtered_df[filtered_df["brand"].isin(selected_brands)]
        if selected_fuels:
            filtered_df = filtered_df[filtered_df["fuel_type"].isin(selected_fuels)]

        brand_summary = (
            filtered_df.groupby("brand", as_index=False)
            .agg(
                median_price=("selling_price", "median"),
                listings=("selling_price", "count"),
            )
            .sort_values(by="median_price", ascending=False)
        )
        brand_summary["median_price"] = brand_summary["median_price"].round(2)

        with st.container(border=True):
            st.subheader("Median resale price by brand", anchor=False)
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis"},
                    "dataset": {"source": brand_summary},
                    "xAxis": {"type": "category", "axisLabel": {"interval": 0, "rotate": 20}},
                    "yAxis": {"type": "value", "name": "Median price (₹ Lakhs)"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "Median price (Lakhs)",
                            "encode": {
                                "x": "brand",
                                "y": "median_price",
                                "tooltip": ["brand", "median_price", "listings"],
                            },
                        }
                    ],
                },
                height=300,
                alt="Bar chart of median used car resale price across automotive brands",
            )

        with st.container(border=True):
            st.subheader(f"Cleaned dataset records ({len(filtered_df):,} rows)", anchor=False)
            st.dataframe(
                filtered_df,
                hide_index=True,
                column_config={
                    "selling_price": st.column_config.NumberColumn(
                        "Selling price", format="₹ %.2f L"
                    ),
                    "year": st.column_config.NumberColumn("Year", format="%d"),
                    "km_driven": st.column_config.NumberColumn("Km driven", format="%d km"),
                    "mileage_kmpl": st.column_config.NumberColumn("Mileage", format="%.2f"),
                    "engine_cc": st.column_config.NumberColumn("Engine (CC)", format="%d"),
                    "max_power_bhp": st.column_config.NumberColumn("Power (bhp)", format="%.1f"),
                },
                alt="Cleaned automotive pricing dataset table",
            )

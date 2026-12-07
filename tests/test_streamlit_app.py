"""Headless UI behavior tests for the Streamlit application using AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_FILE = str(Path(__file__).resolve().parents[1] / "app.py")


def _extract_lakhs(metric_value: str) -> float:
    return float(metric_value.replace("₹", "").replace("Lakhs", "").strip())


def test_app_loads_and_predicts_initial_vehicle() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    assert not at.exception
    assert not at.error
    assert len(at.metric) >= 7
    assert len(at.echarts_chart) >= 1

    predicted = _extract_lakhs(at.metric[0].value)
    assert predicted > 0.5


def test_brand_switch_updates_model_and_prediction() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    initial_price = _extract_lakhs(at.metric[0].value)

    at.selectbox(key="brand").select("Toyota").run()
    assert not at.exception
    assert at.selectbox(key="model_name").value in {"Fortuner", "Glanza", "Innova Crysta"}

    at.selectbox(key="model_name").select("Fortuner").run()
    assert not at.exception
    fortuner_price = _extract_lakhs(at.metric[0].value)
    assert fortuner_price > initial_price


def test_older_year_reduces_predicted_price() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=15).run()
    price_2021 = _extract_lakhs(at.metric[0].value)

    at.slider(key="year").set_value(2015).run()
    assert not at.exception
    price_2015 = _extract_lakhs(at.metric[0].value)
    assert price_2015 < price_2021

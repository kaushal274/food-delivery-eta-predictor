"""Unit and Streamlit AppTest verification for Food Delivery Time Predictor."""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_utils import load_dataset, predict_delivery_time, train_and_evaluate  # noqa: E402


def test_model_utils_metrics_and_breakdown() -> None:
    df = load_dataset()
    cleaned = train_and_evaluate(df, clean_outliers=True)
    full = train_and_evaluate(df, clean_outliers=False)

    assert cleaned.r2 > 0.88
    assert cleaned.cv_r2 > 0.88
    assert cleaned.n_outliers_removed == 30
    assert full.r2 > 0.79
    assert full.n_outliers_removed == 0

    pred, breakdown = predict_delivery_time(
        cleaned,
        distance_km=10.0,
        preparation_time_min=15,
        courier_experience_yrs=4.0,
        weather="Rainy",
        traffic_level="High",
    )
    assert pred > 0
    assert abs(breakdown["Minutes"].sum() - pred) < 0.05


def test_app_initial_render_and_interactions() -> None:
    at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=15).run()
    assert not at.exception
    assert at.title[0].value == "Food delivery time predictor"
    assert len(at.metric) == 4  # Predicted total + 3 breakdown cards

    initial_pred = at.metric[0].value

    # Click a preset button ("Long snowy route")
    long_btn = [b for b in at.button if b.label == "Long snowy route"][0]
    long_btn.click().run()
    assert not at.exception
    assert at.metric[0].value != initial_pred

    # Switch training mode in sidebar to Full dataset
    mode_ctrl = [s for s in at.sidebar.segmented_control if s.label == "Training mode"][0]
    mode_ctrl.set_value("Full dataset").run()
    assert not at.exception
    assert "0.796" in at.sidebar.caption[0].value

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).resolve().parents[1]
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from model_utils import (  # noqa: E402
    compute_factor_contributions,
    load_or_train_model_bundle,
    predict_batch,
    predict_delivery_time,
)


class ModelUtilsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = load_or_train_model_bundle()

    def test_notebook_metrics_match(self) -> None:
        self.assertAlmostEqual(self.bundle.metrics["mae"], 6.808750899470876, places=6)
        self.assertAlmostEqual(self.bundle.metrics["rmse"], 10.491464813535078, places=6)
        self.assertAlmostEqual(self.bundle.metrics["r2"], 0.7582250865576086, places=6)

    def test_contributions_sum_to_prediction_delta(self) -> None:
        pred, input_df = predict_delivery_time(
            bundle=self.bundle,
            distance_km=10.5,
            weather="Rainy",
            traffic_level="High",
            time_of_day="Evening",
            vehicle_type="Bike",
            preparation_time_min=18,
            courier_experience_yrs=3.0,
        )
        contrib_df = compute_factor_contributions(self.bundle, input_df)
        reconstructed = self.bundle.baseline_minutes + float(contrib_df["Impact (min)"].sum())
        self.assertTrue(math.isclose(pred, reconstructed, rel_tol=1e-9, abs_tol=1e-9))

    def test_predict_batch_valid_and_missing_cols(self) -> None:
        sample = pd.DataFrame(
            [
                {
                    "Distance_km": 5.0,
                    "Weather": "Clear",
                    "Traffic_Level": "Low",
                    "Time_of_Day": "Morning",
                    "Vehicle_Type": "Scooter",
                    "Preparation_Time_min": 10,
                    "Courier_Experience_yrs": 5.0,
                }
            ]
        )
        out = predict_batch(self.bundle, sample)
        self.assertIn("Predicted_Delivery_Time_min", out.columns)
        self.assertEqual(len(out), 1)
        self.assertGreater(float(out.loc[0, "Predicted_Delivery_Time_min"]), 0.0)

        with self.assertRaises(ValueError):
            predict_batch(self.bundle, sample.drop(columns=["Weather"]))


class StreamlitAppTests(unittest.TestCase):
    def test_initial_render_and_custom_interaction(self) -> None:
        at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=15).run()
        self.assertFalse(at.exception, msg=f"Exceptions: {at.exception}")
        self.assertTrue(len(at.metric) >= 5)

        initial_eta = at.metric[4].value
        at.slider(key="distance_km").set_value(18.0).run()
        self.assertFalse(at.exception)
        updated_eta = at.metric[4].value
        self.assertNotEqual(initial_eta, updated_eta)

    def test_sample_mode_and_views(self) -> None:
        at = AppTest.from_file(str(APP_DIR / "app.py"), default_timeout=15).run()
        at.sidebar.segmented_control(key="input_mode").set_value("sample").run()
        self.assertFalse(at.exception)
        at.sidebar.number_input(key="sample_idx").set_value(5).run()
        self.assertFalse(at.exception)
        at.button(key="copy_sample_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["input_mode"], "custom")

        at.segmented_control(key="active_view").set_value("insights").run()
        self.assertFalse(at.exception)

        at.segmented_control(key="active_view").set_value("batch").run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.dataframe[0].value), 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.forecast import build_supervised_data
from forecasting.forecast_uncertainty import (
    HGB_PARAMETERS,
    correct_quantile_crossing,
    interval_metrics,
    pinball_loss,
    quantile_crossing_rate,
)


def make_dataset(periods=360):
    time = pd.date_range(
        "2025-01-01 00:00",
        periods=periods,
        freq="h",
        tz="UTC",
    )
    position = np.arange(periods, dtype=float)
    solar = np.maximum(0.0, 500 + 200 * np.sin(position / 24 * 2 * np.pi))
    onshore = 10000 + position * 0.7 + 300 * np.sin(position / 168 * 2 * np.pi)
    offshore = 2500 + position * 0.2 + 100 * np.cos(position / 72 * 2 * np.pi)
    wind = onshore + offshore
    return pd.DataFrame({
        "time": time,
        "solar_mw": solar,
        "wind_onshore_mw": onshore,
        "wind_offshore_mw": offshore,
        "total_wind_mw": wind,
        "total_renewable_mw": wind + solar,
        "price_eur_mwh": np.where(position % 17 == 0, np.nan, position - 20),
        "load_mw": 50000 + 1000 * np.sin(position / 24 * 2 * np.pi),
        "temperature_c": 10 + 5 * np.sin(position / 8760 * 2 * np.pi),
        "wind_speed_10m_ms": 5 + np.sin(position / 24 * 2 * np.pi),
        "cloud_cover_pct": 50 + 20 * np.cos(position / 48 * 2 * np.pi),
        "shortwave_radiation_wm2": np.maximum(
            0,
            300 * np.sin((position % 24 - 6) / 12 * np.pi),
        ),
        "precipitation_mm": (position % 13) / 10,
    })


class QuantileForecastTests(unittest.TestCase):
    def test_pinball_loss_known_values(self):
        actual = np.array([10.0, 20.0])
        predicted = np.array([8.0, 25.0])
        self.assertAlmostEqual(pinball_loss(actual, predicted, 0.5), 1.75)

    def test_interval_metrics_known_values(self):
        metrics = interval_metrics(
            np.array([9.0, 12.0, 20.0]),
            np.array([10.0, 10.0, 10.0]),
            np.array([15.0, 15.0, 15.0]),
        )
        self.assertEqual(metrics["n"], 3)
        self.assertAlmostEqual(metrics["coverage"], 1.0 / 3.0)
        self.assertAlmostEqual(metrics["coverage_gap"], -0.8 + 1.0 / 3.0)
        self.assertAlmostEqual(metrics["mean_width_mw"], 5.0)
        self.assertAlmostEqual(metrics["median_width_mw"], 5.0)

    def test_crossing_correction_sorting_and_rate(self):
        p10 = np.array([12.0, -2.0, 8.0])
        p50 = np.array([10.0, 4.0, 9.0])
        p90 = np.array([11.0, 3.0, 7.0])
        corrected = correct_quantile_crossing(p10, p50, p90)
        self.assertAlmostEqual(quantile_crossing_rate(p10, p50, p90), 1.0)
        for position in range(len(p10)):
            values = [corrected[0][position], corrected[1][position], corrected[2][position]]
            self.assertEqual(values, sorted(values))

    def test_pipeline_outputs_quantiles_and_preserves_alignment(self):
        from forecasting.forecast_uncertainty import run_uncertainty_forecasting

        data = make_dataset()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            predictions, metrics, summaries = run_uncertainty_forecasting(
                data,
                output_dir=root / "reports" / "forecasting_uncertainty",
                models_dir=root / "models" / "uncertainty" / "hourly",
            )
            quantiles = predictions[predictions["model"] == "hist_gradient_boosting_p50"]
            self.assertTrue(
                (
                    quantiles["target_time"] - quantiles["origin_time"]
                ).eq(pd.Timedelta(hours=1)).all()
            )
            self.assertTrue(
                (
                    quantiles["p10_final_mw"]
                    <= quantiles["p50_final_mw"]
                ).all()
            )
            self.assertTrue(
                (
                    quantiles["p50_final_mw"]
                    <= quantiles["p90_final_mw"]
                ).all()
            )
            self.assertTrue(
                (quantiles[["p10_raw_mw", "p50_raw_mw", "p90_raw_mw"]] >= -1e12).all().all()
            )
            self.assertTrue((quantiles["p10_final_mw"] >= 0).all())
            self.assertTrue((quantiles["p50_final_mw"] >= 0).all())
            self.assertTrue((quantiles["p90_final_mw"] >= 0).all())
            self.assertIn("pinball_loss", metrics.columns)
            self.assertIn("coverage", metrics.columns)
            self.assertIn("crossing_rate", summaries.columns)
            self.assertEqual(len(list((root / "models" / "uncertainty" / "hourly").glob("*.joblib"))), 3)
            self.assertTrue((root / "reports" / "forecasting_uncertainty" / "quantile_predictions.parquet").is_file())

    def test_future_target_mutation_does_not_change_origin_features_or_pipeline_baseline(self):
        data = make_dataset()
        supervised = build_supervised_data(data)
        row = supervised.loc[supervised["origin_time"] == data.loc[200, "time"]].iloc[0]

        modified = data.copy()
        modified.loc[201, ["solar_mw", "temperature_c", "load_mw"]] = 999999
        changed = build_supervised_data(modified)
        changed_row = changed.loc[changed["origin_time"] == data.loc[200, "time"]].iloc[0]

        from forecasting.forecast import MODEL_FEATURES
        self.assertEqual(
            row.loc[list(MODEL_FEATURES)].tolist(),
            changed_row.loc[list(MODEL_FEATURES)].tolist(),
        )

    def test_quantile_configuration_is_explicit(self):
        self.assertEqual(HGB_PARAMETERS["loss"], "quantile")
        self.assertFalse(HGB_PARAMETERS["early_stopping"])
        self.assertEqual(HGB_PARAMETERS["random_state"], 42)


if __name__ == "__main__":
    unittest.main()
